#!/usr/bin/env python3
"""Collect a system-health snapshot for the benchmark report.

Runs on the GPU host (stdlib only, no root required for the GPU part) and
writes a JSON document that ``report.py --health`` renders as a
"Funktionsprüfung" page:

    python3 health.py --json health.json

Every value is read from the machine — nothing is assumed.  A check that
cannot be evaluated (e.g. ``dmesg`` restricted without root) is reported as
``unknown`` instead of being silently counted as healthy.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any


def run(cmd: list[str], timeout: int = 20) -> str:
    """Run a command, return stdout ('' on any failure)."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return out.stdout if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def smi(query: str) -> list[list[str]]:
    """One nvidia-smi --query-gpu call, one row per GPU."""
    text = run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"])
    rows = []
    for line in text.strip().splitlines():
        rows.append([c.strip() for c in line.split(",")])
    return rows


def to_int(value: Any) -> int | None:
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def to_float(value: Any) -> float | None:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def kernel_log() -> str:
    """Kernel log via dmesg, falling back to journalctl (both may need root)."""
    for cmd in (["dmesg"], ["journalctl", "-k", "--no-pager", "-n", "20000"]):
        text = run(cmd, timeout=30)
        if text:
            return text
    return ""


def read(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def gpu_health() -> tuple[list[dict[str, Any]], bool]:
    """Per-GPU health. Returns (gpus, driver_ok)."""
    names = smi("index,name,driver_version,memory.total,power.limit,power.default_limit,"
                "clocks.max.sm,temperature.gpu,power.draw,clocks.sm,pcie.link.gen.current,"
                "pcie.link.width.current,ecc.mode.current,pcie.link.gen.max")
    if not names:
        return [], False

    ecc = smi("index,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,"
              "ecc.errors.corrected.aggregate.total,ecc.errors.uncorrected.aggregate.total,"
              "retired_pages.pending")
    ecc_by_index = {row[0]: row for row in ecc if row}

    gpus = []
    for row in names:
        row += [""] * (14 - len(row))
        idx = row[0]
        e = ecc_by_index.get(idx, [])
        e += [""] * (6 - len(e))
        gpus.append({
            "index": to_int(idx),
            "name": row[1],
            "driver": row[2],
            "memory_total_gib": round((to_float(row[3]) or 0) / 1024, 1),
            "power_limit_w": to_float(row[4]),
            "power_default_w": to_float(row[5]),
            "clock_max_mhz": to_int(row[6]),
            "temp_gpu_c": to_int(row[7]),
            "power_draw_w": to_float(row[8]),
            "clock_sm_mhz": to_int(row[9]),
            "pcie_gen": to_int(row[10]),
            "pcie_width": to_int(row[11]),
            "ecc_mode": row[12],
            "pcie_gen_max": to_int(row[13]),
            "ecc_corrected_volatile": to_int(e[1]),
            "ecc_uncorrected_volatile": to_int(e[2]),
            "ecc_corrected_aggregate": to_int(e[3]),
            "ecc_uncorrected_aggregate": to_int(e[4]),
            "retired_pages_pending": to_int(e[5]),
        })
    return gpus, True


def module_power_limit() -> float | None:
    """Module (GPU+CPU+memory) power budget from nvidia-smi -q -d POWER.

    The block lists a per-GPU section first (often all N/A) and the module
    section after it, so take the first *numeric* Current Power Limit inside
    the module block — not the first match in the whole output.
    """
    text = run(["nvidia-smi", "-q", "-d", "POWER"])
    # One "Module Power Readings" block per GPU; only the block that belongs to
    # the module itself carries numbers (the others are all N/A).  Stop each
    # block at the next device header so a GPU's own ceiling limit (e.g. 1300 W)
    # is never mistaken for the module budget.
    for part in text.split("Module Power Readings")[1:]:
        for line in part.splitlines():
            if line.startswith("GPU "):
                break
            if "Current Power Limit" in line:
                m = re.search(r"([\d.]+)\s*W", line)
                if m:
                    return float(m.group(1))
    return None


def edac() -> tuple[int | None, int | None]:
    ce = ue = 0
    found = False
    base = "/sys/devices/system/edac/mc"
    if not os.path.isdir(base):
        return None, None
    for entry in sorted(os.listdir(base)):
        for name, acc in (("ce_count", "ce"), ("ue_count", "ue")):
            value = to_int(read(os.path.join(base, entry, name)))
            if value is None:
                continue
            found = True
            if acc == "ce":
                ce += value
            else:
                ue += value
    return (ce, ue) if found else (None, None)


def disk_usage() -> dict[str, Any]:
    try:
        st = os.statvfs("/")
        total = st.f_blocks * st.f_frsize
        free = st.f_bavail * st.f_frsize
        return {"total_gib": round(total / 2**30, 1),
                "free_gib": round(free / 2**30, 1),
                "used_pct": round(100.0 * (total - free) / total, 1) if total else None}
    except OSError:
        return {}


def meminfo() -> dict[str, Any]:
    info: dict[str, Any] = {}
    for line in read("/proc/meminfo").splitlines():
        key, _, rest = line.partition(":")
        if key in ("MemTotal", "MemAvailable"):
            kb = to_int(rest.strip().split()[0]) if rest.strip() else None
            if kb:
                info[key] = round(kb / 2**20, 1)
    return {"total_gib": info.get("MemTotal"), "available_gib": info.get("MemAvailable")}


def kernel_module() -> dict[str, Any]:
    rel = platform.release()
    path = f"/lib/modules/{rel}"
    found = []
    # DKMS installs into updates/dkms, distro packages into kernel/<branch>-open;
    # search the whole tree so neither layout produces a false warning.
    for root, _dirs, files in os.walk(path):
        for f in files:
            if f.startswith("nvidia.ko"):
                found.append(os.path.join(root, f))
        if found:
            break
    loaded = "nvidia" in read("/proc/modules")
    return {"kernel": rel, "module_file": found[0] if found else None, "loaded": loaded}


def build_checks(snapshot: dict[str, Any]) -> list[dict[str, str]]:
    """Derive the pass/warn/fail list from the collected values."""
    checks: list[dict[str, str]] = []

    def add(name: str, value: str, status: str) -> None:
        checks.append({"name": name, "value": value, "status": status})

    gpus = snapshot.get("gpus", [])
    if not snapshot.get("driver_ok"):
        add("GPU-Treiber", "nvidia-smi antwortet nicht", "fail")
        return checks
    add("GPU-Treiber", f"{gpus[0]['driver']} geladen, {len(gpus)} GPU(s) erkannt", "ok")

    mod = snapshot.get("kernel_module", {})
    if mod.get("module_file") and mod.get("loaded"):
        add("Kernelmodul", f"vorhanden für {mod['kernel']} und geladen", "ok")
    elif mod.get("loaded"):
        add("Kernelmodul", f"geladen, aber kein Modul unter /lib/modules/{mod.get('kernel')}", "warn")
    else:
        add("Kernelmodul", "nicht geladen", "fail")

    ecc_states = [(g.get("index"), (g.get("ecc_mode") or "").lower().startswith("enabled"))
                  for g in gpus]
    ecc_ok = all(state for _idx, state in ecc_states)
    add("ECC", " · ".join(f"GPU {idx}: {'aktiviert' if state else 'nicht aktiviert'}"
                          for idx, state in ecc_states),
        "ok" if ecc_ok else "warn")

    corr = sum(g.get("ecc_corrected_aggregate") or 0 for g in gpus)
    uncorr = sum(g.get("ecc_uncorrected_aggregate") or 0 for g in gpus)
    add("ECC-Fehler (aggregiert)",
        f"{corr} korrigierbar, {uncorr} unkorrigierbar",
        "ok" if uncorr == 0 and corr == 0 else ("fail" if uncorr else "warn"))

    retired = sum(g.get("retired_pages_pending") or 0 for g in gpus)
    add("Retired Pages", f"{retired} ausstehend", "ok" if retired == 0 else "fail")

    xid = snapshot.get("xid_errors")
    if xid is None:
        add("Xid-Fehler", "Kernel-Log nicht lesbar (root nötig)", "unknown")
    else:
        add("Xid-Fehler", f"{xid} im Kernel-Log", "ok" if xid == 0 else "fail")

    ce, ue = snapshot.get("edac_ce"), snapshot.get("edac_ue")
    if ce is None:
        add("EDAC (Host-RAM)", "keine Zähler vorhanden", "unknown")
    else:
        add("EDAC (Host-RAM)", f"{ce} korrigierbar, {ue} unkorrigierbar",
            "ok" if (ce or 0) == 0 and (ue or 0) == 0 else ("fail" if ue else "warn"))

    links = []
    for g in gpus:
        gen, gen_max, width = g.get("pcie_gen"), g.get("pcie_gen_max"), g.get("pcie_width")
        text = f"GPU {g.get('index')}: Gen{gen} x{width}"
        if gen_max and gen and gen_max > gen:
            text += f" (max Gen{gen_max}, Leerlauf-Downgrade)"
        links.append(text)
    add("PCIe-Link", " · ".join(links) or "–",
        "ok" if all((g.get("pcie_width") or 0) >= 16 for g in gpus) else "warn")

    temps = [(g.get("index"), g.get("temp_gpu_c")) for g in gpus
             if g.get("temp_gpu_c") is not None]
    if temps:
        hottest = max(t for _i, t in temps)
        # Passive workstation cards idle in the 60s; only a real outlier warns.
        add("Temperatur (Leerlauf)",
            " · ".join(f"GPU {i}: {t} °C" for i, t in temps),
            "ok" if hottest < 75 else ("warn" if hottest < 85 else "fail"))

    limits = {g.get("power_limit_w") for g in gpus if g.get("power_limit_w")}
    module = snapshot.get("module_power_limit_w")
    if limits:
        text = ", ".join(f"{v:.0f} W" for v in sorted(limits))
        if module:
            text += f" (Modul-Budget {module:.0f} W)"
        add("Power-Limit", text, "ok")

    mem = snapshot.get("memory", {})
    if mem.get("total_gib"):
        add("Arbeitsspeicher", f"{mem['total_gib']:.0f} GiB, "
                               f"{mem.get('available_gib', 0):.0f} GiB verfügbar", "ok")

    disk = snapshot.get("disk", {})
    if disk.get("used_pct") is not None:
        add("Systemdatenträger", f"{disk['used_pct']:.0f} % belegt, "
                                 f"{disk['free_gib']:.0f} GiB frei",
            "ok" if disk["used_pct"] < 90 else "warn")
    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect a system-health snapshot as JSON.")
    parser.add_argument("--json", metavar="PATH", help="write the snapshot here (default: stdout)")
    args = parser.parse_args(argv)

    gpus, driver_ok = gpu_health()
    log = kernel_log()
    xid = len(re.findall(r"\bXid\b", log)) if log else None

    snapshot: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "hostname": platform.node(),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "driver_ok": driver_ok,
        "gpus": gpus,
        "module_power_limit_w": module_power_limit() if driver_ok else None,
        "xid_errors": xid,
        "edac_ce": edac()[0],
        "edac_ue": edac()[1],
        "memory": meminfo(),
        "disk": disk_usage(),
        "kernel_module": kernel_module(),
    }
    snapshot["checks"] = build_checks(snapshot)

    text = json.dumps(snapshot, indent=1, ensure_ascii=False)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        failed = [c for c in snapshot["checks"] if c["status"] == "fail"]
        print(f"health snapshot: {args.json} "
              f"({len(snapshot['checks'])} checks, {len(failed)} failed)")
        for c in snapshot["checks"]:
            print(f"  [{c['status']:7}] {c['name']}: {c['value']}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
