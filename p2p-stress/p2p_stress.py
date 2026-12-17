#!/usr/bin/env python3
"""PCIe / interconnect stress test for multi-GPU machines.

Auto-detects the GPU topology and stresses every data path that can fail:

  p2p     peer-to-peer copies between every GPU pair (full duplex), verified
  host    the same data volume staged through host memory (control: no peer traffic)
  single  per-GPU local HBM copy (no PCIe traffic at all)
  nccl    NCCL all_reduce across all GPUs (the pattern vLLM TP=N uses)
  system  p2p + CPU + memory + NVMe load at the same time
  all     p2p, host, single, nccl

While a phase runs, background monitors record the PCIe AER registers
(setpci), the kernel log (Xid / AER) and the BMC (power, temperature, PSU)
so a hard lockup leaves evidence behind.  Every log line is fsync'ed.

Exit status: 0 = all phases passed, 1 = data corruption or a monitor saw an
error, 2 = not enough GPUs for the requested phase.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback

GB = 1 << 30

# --------------------------------------------------------------------------- #
# Logging — every line is fsync'ed so the last record survives a hard crash
# --------------------------------------------------------------------------- #
_logf = None
_log_path = None


def set_log_path(path: str) -> None:
    global _log_path
    _log_path = path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)


def log(msg: str) -> None:
    global _logf
    if _logf is None:
        _logf = open(_log_path or "p2p-stress.log", "a", buffering=1)
    line = "%s [pid %d] %s" % (time.strftime("%Y-%m-%dT%H:%M:%S"), os.getpid(), msg)
    print(line, flush=True)
    _logf.write(line + "\n")
    _logf.flush()
    os.fsync(_logf.fileno())


# --------------------------------------------------------------------------- #
# GPU / topology detection
# --------------------------------------------------------------------------- #
def _run(cmd: list[str], timeout: float = 5.0) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout).stdout.strip()
    except Exception:
        return ""


def _kfd_gpu_nodes() -> list[dict]:
    """AMD GPUs in HIP device order from the KFD topology.

    HIP enumerates devices in KFD topology node order (CPU nodes have
    ``simd_count 0`` and are skipped), so the n-th GPU node is torch device n.
    ``location_id`` packs domain:bus:dev.fn and ``unique_id`` is the card's
    serial number.
    """
    base = "/sys/class/kfd/kfd/topology/nodes"
    if not os.path.isdir(base):
        return []
    nodes: list[tuple[int, dict]] = []
    for name in os.listdir(base):
        if not name.isdigit():
            continue
        props: dict[str, str] = {}
        try:
            with open(os.path.join(base, name, "properties")) as fh:
                for line in fh:
                    key, _, value = line.partition(" ")
                    props[key] = value.strip()
        except OSError:
            continue
        # CPU nodes have simd_count 0; every GPU (or XCP partition) has > 0.
        try:
            if int(props.get("simd_count", "0") or 0) <= 0:
                continue
        except ValueError:
            continue
        nodes.append((int(name), props))
    nodes.sort(key=lambda item: item[0])

    out = []
    for index, (_, props) in enumerate(nodes):
        try:
            loc = int(props.get("location_id", "0"), 0)
        except ValueError:
            loc = 0
        bdf = "%04x:%02x:%02x.%x" % (
            (loc >> 32) & 0xFFFF, (loc >> 8) & 0xFF, (loc >> 3) & 0x1F, loc & 0x7
        )
        out.append({"index": index, "bdf": bdf,
                    "serial": props.get("unique_id", "")})
    return out


def detect_gpus() -> list[dict]:
    """Return one dict per visible GPU: index, name, serial, bdf, root_port."""
    import torch

    n = torch.cuda.device_count()
    vendor = "AMD" if getattr(torch.version, "hip", None) else "NVIDIA"
    smi: dict[int, tuple[str, str]] = {}
    if vendor == "NVIDIA":
        out = _run(["nvidia-smi", "--query-gpu=index,serial,pci.bus_id",
                    "--format=csv,noheader,nounits"])
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and parts[0].isdigit():
                smi[int(parts[0])] = (parts[1], parts[2])
    else:
        for node in _kfd_gpu_nodes():
            smi[node["index"]] = (node["serial"], node["bdf"])

    gpus = []
    for i in range(n):
        name = torch.cuda.get_device_name(i)
        serial, bdf = smi.get(i, ("", ""))
        # nvidia-smi reports 00000000:01:00.0 — normalise to 01:00.0
        bdf = bdf.split(":")[-2] + ":" + bdf.split(":")[-1] if bdf.count(":") >= 2 else bdf
        bdf = bdf.lower()
        root_port = ""
        if bdf:
            try:
                link = os.path.realpath(f"/sys/bus/pci/devices/0000:{bdf}")
                parent = os.path.basename(os.path.dirname(link))
                root_port = parent.replace("0000:", "")
            except Exception:
                pass
        gpus.append({"index": i, "name": name, "serial": serial,
                     "bdf": bdf, "root_port": root_port})
    return gpus


def _pcie_topology() -> str:
    """Vendor neutral PCIe topology summary straight from sysfs."""
    lines = []
    for g in detect_gpus():
        bdf = g["bdf"]
        if not bdf:
            continue
        dev = f"/sys/bus/pci/devices/0000:{bdf}"

        def rd(attr: str) -> str:
            try:
                with open(os.path.join(dev, attr)) as fh:
                    return fh.read().strip()
            except OSError:
                return "?"

        lines.append(
            "GPU%d %s  link=%s x%s (max %s x%s)  numa=%s  root_port=%s"
            % (g["index"], bdf, rd("current_link_speed"), rd("current_link_width"),
               rd("max_link_speed"), rd("max_link_width"), rd("numa_node"),
               g["root_port"])
        )
    return "\n".join(lines)


def detect_topology() -> str:
    """Topology matrix: nvidia-smi on NVIDIA, amd-smi/rocm-smi on AMD, sysfs."""
    if shutil.which("nvidia-smi"):
        out = _run(["nvidia-smi", "topo", "-m"], timeout=10.0)
        if out:
            return out
    for cmd in (["amd-smi", "topo"], ["rocm-smi", "--showtopo"]):
        if shutil.which(cmd[0]):
            out = _run(cmd, timeout=20.0)
            if out:
                return out
    return _pcie_topology()


def is_nvlink(topology: str) -> bool:
    """True when the topology matrix shows NVLink between GPUs."""
    return bool(re.search(r"\bNV\d+\b", topology))


def is_xgmi(topology: str) -> bool:
    """True when the topology shows AMD xGMI (Infinity Fabric) links."""
    return bool(re.search(r"\bXGMI\b|hive", topology, re.IGNORECASE))


# --------------------------------------------------------------------------- #
# Monitors — run in background threads while a phase is active
# --------------------------------------------------------------------------- #
_PCIE_UE_BITS: dict[int, str] = {
    4: "DLP", 5: "SurpriseDown", 12: "PoisonedTLP", 13: "FlowCtl",
    14: "CplTimeout", 15: "CplAbort", 16: "UnxCpl", 17: "RxOverflow",
    18: "MalfTLP", 19: "ECRC", 20: "UnsupReq", 21: "ACSViolation",
    22: "Internal", 26: "PoisonTLPBlocked",
}


def _decode_ue(ue: str) -> str:
    """Human readable names of the set bits in an AER UE status hex value."""
    try:
        value = int(ue, 16)
    except ValueError:
        return ""
    names = [name for bit, name in _PCIE_UE_BITS.items() if value & (1 << bit)]
    return "+".join(names)


class AerMonitor(threading.Thread):
    """Poll the PCIe AER status registers of every GPU and its root port.

    Root ports frequently carry stale status bits from before the test (nobody
    clears them, and a card that dropped off the bus leaves Surprise Down /
    Completer Abort latched).  Those are logged once as the baseline and do
    NOT count as events — only a *change* against the previous sample does,
    so the event counter means "an error happened while we were running".
    """

    def __init__(self, devices: list[tuple[str, str]], log_path: str,
                 interval: float = 1.0):
        super().__init__(daemon=True)
        self.devices = devices
        self.log_path = log_path
        self.interval = interval
        self.stop_event = threading.Event()
        self.events = 0

    def run(self) -> None:
        f = open(self.log_path, "a", buffering=1)
        last: dict[str, tuple[str, str, str]] = {}
        while not self.stop_event.is_set():
            ts = time.strftime("%Y-%m-%dT%H:%M:%S")
            parts = [ts]
            for label, bdf in self.devices:
                try:
                    out = subprocess.run(
                        ["setpci", "-s", bdf, "1bc.l", "1c8.l", "1c4.l"],
                        capture_output=True, text=True, timeout=2,
                    ).stdout.split()
                    if len(out) >= 3:
                        ue, ce, sv = out[0], out[1], out[2]
                        prev = last.get(label)
                        if prev is None:
                            note = _decode_ue(ue)
                            parts.append(
                                f"{label} baseline UE={ue} CE={ce} SV={sv}"
                                + (f" ({note})" if note else ""))
                        elif (ue, ce, sv) != prev:
                            self.events += 1
                            note = _decode_ue(ue) if ue != prev[0] else _decode_ue(ce)
                            parts.append(
                                f"{label} NEW EVENT UE={ue} CE={ce} SV={sv}"
                                + (f" ({note})" if note else ""))
                        else:
                            parts.append(f"{label} UE={ue} CE={ce} SV={sv}")
                        last[label] = (ue, ce, sv)
                    else:
                        parts.append(f"{label} DEAD")
                        if last.get(label) != ("DEAD", "", ""):
                            self.events += 1
                        last[label] = ("DEAD", "", "")
                except Exception:
                    parts.append(f"{label} ERR")
            f.write("  ".join(parts) + "\n")
            f.flush()
            os.fsync(f.fileno())
            time.sleep(self.interval)
        f.close()


_NVIDIA_EVENT_RE = re.compile(r"NVRM: Xid")
_AER_EVENT_RE = re.compile(r"AER: aer_status")
# amdgpu / KFD errors that mean a card or its PCIe link misbehaved under load:
# GPU resets, ring timeouts, page faults, RAS/MES/SMU failures, device loss.
_AMD_EVENT_RE = re.compile(
    r"amdgpu.*(GPU reset|ring .*timeout|timed out|page fault|PROTECTION_FAULT|"
    r"\[gfxhub|\[mmhub|IH ring|Fatal error|device lost|GPU hang|failed to|"
    r"RAS.*(error|fault)|MES.*(fail|error|timeout)|SMU.*(fail|error|timeout))"
    r"|kfd.*(fail|error|reset|timeout)",
    re.IGNORECASE,
)


class KernelMonitor(threading.Thread):
    """Stream the kernel log and count GPU / AER error lines.

    NVIDIA reports faults as ``NVRM: Xid``; AMD reports them as amdgpu GPU
    resets, ring timeouts and page faults.  Both are counted in
    ``gpu_events`` (``xid_events`` stays NVIDIA-only for compatibility).
    """

    def __init__(self, log_path: str):
        super().__init__(daemon=True)
        self.log_path = log_path
        self.stop_event = threading.Event()
        self.xid_events = 0
        self.gpu_events = 0
        self.aer_events = 0

    def _open_stream(self) -> subprocess.Popen | None:
        """Start a follow-mode kernel log stream (journald, else dmesg -w)."""
        candidates = [
            ["journalctl", "-k", "-f", "-o", "short-precise", "--no-pager"],
            ["dmesg", "-w", "--time-format", "iso"],
        ]
        for cmd in candidates:
            if not shutil.which(cmd[0]):
                continue
            try:
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                )
            except Exception:
                continue
            # A container without CAP_SYSLOG / journal access exits at once.
            time.sleep(0.5)
            if proc.poll() is None:
                return proc
            proc.terminate()
        return None

    def run(self) -> None:
        f = open(self.log_path, "a", buffering=1)
        proc = self._open_stream()
        if proc is None or proc.stdout is None:
            f.write("# kernel monitor unavailable (needs journald or "
                    "CAP_SYSLOG; run the container with --privileged)\n")
            f.close()
            return
        try:
            for line in proc.stdout:
                if self.stop_event.is_set():
                    break
                nvidia = bool(_NVIDIA_EVENT_RE.search(line))
                amd = bool(_AMD_EVENT_RE.search(line))
                aer = bool(_AER_EVENT_RE.search(line))
                if nvidia:
                    self.xid_events += 1
                if nvidia or amd:
                    self.gpu_events += 1
                if aer:
                    self.aer_events += 1
                if nvidia or amd or aer:
                    f.write(line)
                    f.flush()
                    os.fsync(f.fileno())
        finally:
            proc.terminate()
            f.close()


class BmcMonitor(threading.Thread):
    """Poll the BMC for power / thermal / PSU faults (optional)."""

    def __init__(self, log_path: str, interval: float = 2.0):
        super().__init__(daemon=True)
        self.log_path = log_path
        self.interval = interval
        self.stop_event = threading.Event()
        self.faults = 0

    def run(self) -> None:
        if not _run(["which", "ipmitool"]):
            return
        f = open(self.log_path, "a", buffering=1)
        while not self.stop_event.is_set():
            ts = time.strftime("%Y-%m-%dT%H:%M:%S")
            out = _run(["ipmitool", "sdr"], timeout=5.0)
            lines = [l for l in out.splitlines()
                     if any(k in l for k in ("PSU1 Power Out", "PSU2 Power Out",
                                             "+12V", "CPU_Power", "CPU1 Temperature",
                                             "Power Overload", "Main Power Fault"))]
            f.write(f"### {ts}\n" + "\n".join(lines) + "\n")
            f.flush()
            os.fsync(f.fileno())
            if "Power Overload" in out and "true" in out.lower():
                self.faults += 1
            time.sleep(self.interval)
        f.close()


class LinkMonitor(threading.Thread):
    """Record link state (speed/width) and replay counters every 5 s."""

    def __init__(self, devices: list[tuple[str, str]], log_path: str,
                 interval: float = 5.0):
        super().__init__(daemon=True)
        self.devices = devices
        self.log_path = log_path
        self.interval = interval
        self.stop_event = threading.Event()

    def run(self) -> None:
        f = open(self.log_path, "a", buffering=1)
        while not self.stop_event.is_set():
            ts = time.strftime("%Y-%m-%dT%H:%M:%S")
            f.write(f"### {ts}\n")
            for label, bdf in self.devices:
                out = _run(["lspci", "-vv", "-s", bdf], timeout=3.0)
                for line in out.splitlines():
                    if any(k in line for k in ("LnkSta:", "CESta:", "UESta:", "DpcSta:")):
                        f.write(f"{label} {line.strip()}\n")
                # amdgpu exposes the estimated PCIe bandwidth and the GPU /
                # memory busy percentages per device in sysfs.
                dev = f"/sys/bus/pci/devices/0000:{bdf}"
                for attr in ("pcie_bw", "gpu_busy_percent", "mem_busy_percent"):
                    try:
                        with open(os.path.join(dev, attr)) as fh:
                            f.write(f"{label} {attr}={fh.read().strip()}\n")
                    except OSError:
                        pass
            if shutil.which("nvidia-smi"):
                out = _run(["nvidia-smi", "-q"], timeout=5.0)
                for line in out.splitlines():
                    if "Replays Since Reset" in line:
                        f.write(line.strip() + "\n")
            f.flush()
            os.fsync(f.fileno())
            time.sleep(self.interval)
        f.close()


# --------------------------------------------------------------------------- #
# Memory helpers
# --------------------------------------------------------------------------- #
def mem(i: int) -> tuple[int, int]:
    import torch
    free, total = torch.cuda.mem_get_info(i)
    return free, total


def fill_device(i: int, reserve_bytes: int, chunk: int = GB) -> list:
    """Allocate + touch memory until only reserve_bytes remain free."""
    import torch

    keep = []
    free, total = mem(i)
    target = max(0, free - reserve_bytes)
    log("GPU%d %s: free=%.1f GiB / total=%.1f GiB -> filling %.1f GiB"
        % (i, torch.cuda.get_device_name(i), free / GB, total / GB, target / GB))
    done = 0
    while done + chunk <= target:
        try:
            t = torch.empty(chunk, dtype=torch.uint8, device=i)
            t.fill_(0xAB)
            keep.append(t)
            done += chunk
        except Exception:
            log("GPU%d OOM after %.1f GiB" % (i, done / GB))
            break
    torch.cuda.synchronize(i)
    free2, _ = mem(i)
    log("GPU%d filled %.1f GiB, free now %.1f GiB" % (i, done / GB, free2 / GB))
    return keep


def _keep_going(args, it: int, t_begin: float) -> bool:
    if args.iterations and it >= args.iterations:
        return False
    if args.duration and time.time() - t_begin > args.duration:
        return False
    return True


# --------------------------------------------------------------------------- #
# Phases
# --------------------------------------------------------------------------- #
def phase_p2p(args, gpus: list[int]) -> dict:
    """Full-duplex peer copies between every GPU pair, verified every iteration."""
    import torch

    log("=== PHASE p2p: %d GPUs, all pairs, full-duplex peer copies ===" % len(gpus))
    keeps = [fill_device(i, int(args.reserve_gib * GB)) for i in gpus]

    n = int(args.buf_gib * GB) // 4
    refs = [torch.arange(n, dtype=torch.int32, device=i) for i in gpus]
    bufs = [torch.empty(n, dtype=torch.int32, device=i) for i in gpus]
    for i in gpus:
        torch.cuda.synchronize(i)

    pairs = [(a, b) for idx, a in enumerate(gpus) for b in gpus[idx + 1:]]
    log("pairs: %s" % pairs)

    # Peer access (P2P over PCIe / xGMI) is what makes the copy a real
    # GPU-to-GPU transfer instead of a host-staged one.  Report it so a
    # "slow" result can be told apart from a broken link.
    peer_access: dict[str, bool | None] = {}
    for a, b in pairs:
        try:
            peer_access[f"{a}->{b}"] = bool(torch.cuda.can_device_access_peer(a, b))
        except Exception:
            peer_access[f"{a}->{b}"] = None
    log("peer access: %s" % peer_access)

    it = 0
    t_begin = time.time()
    errors = 0
    pair_stats = {f"{a}->{b}": {"iters": 0, "gbps": 0.0} for a, b in pairs}
    while _keep_going(args, it, t_begin):
        it += 1
        for a, b in pairs:
            t0 = time.time()
            bufs[b].copy_(refs[a], non_blocking=True)
            bufs[a].copy_(refs[b], non_blocking=True)
            torch.cuda.synchronize(a)
            torch.cuda.synchronize(b)
            t1 = time.time()

            bad_a = bool((bufs[b] != refs[b]).any().item())
            bad_b = bool((bufs[a] != refs[a]).any().item())
            if bad_a or bad_b:
                errors += 1
                log("!!! DATA CORRUPTION pair %d<->%d: a->b=%s b->a=%s"
                    % (a, b, bad_a, bad_b))

            gbps = 2.0 * args.buf_gib / max(t1 - t0, 1e-9)
            pair_stats[f"{a}->{b}"]["iters"] += 1
            pair_stats[f"{a}->{b}"]["gbps"] = round(gbps, 2)
            log("iter %d pair %d<->%d  %.2f GB/s (%.3fs)  a->b %s  b->a %s"
                % (it, a, b, gbps, t1 - t0,
                   "MISMATCH" if bad_a else "ok",
                   "MISMATCH" if bad_b else "ok"))

    dur = time.time() - t_begin
    log("=== PHASE p2p done: %d iterations in %.1fs, errors=%d ===" % (it, dur, errors))
    return {"iterations": it, "duration_s": round(dur, 1),
            "errors": errors, "pairs": pair_stats, "peer_access": peer_access}


def phase_host(args, gpus: list[int]) -> dict:
    """Same data volume as p2p, but staged through host memory (no peer traffic)."""
    import torch

    log("=== PHASE host: %d GPUs, host-staged copies (NO peer traffic) ===" % len(gpus))
    keeps = [fill_device(i, int(args.reserve_gib * GB)) for i in gpus]

    n = int(args.buf_gib * GB) // 4
    refs = [torch.arange(n, dtype=torch.int32, device=i) for i in gpus]
    bufs = [torch.empty(n, dtype=torch.int32, device=i) for i in gpus]
    try:
        host = torch.empty(n, dtype=torch.int32, pin_memory=True)
        log("host staging buffer is PINNED")
    except Exception as e:
        host = torch.empty(n, dtype=torch.int32)
        log("pinned alloc failed (%s), using pageable host buffer" % e)

    pairs = [(a, b) for idx, a in enumerate(gpus) for b in gpus[idx + 1:]]
    it = 0
    t_begin = time.time()
    errors = 0
    while _keep_going(args, it, t_begin):
        it += 1
        for a, b in pairs:
            t0 = time.time()
            host.copy_(refs[a], non_blocking=True)
            torch.cuda.synchronize(a)          # D2H must land before H2D reads it
            bufs[b].copy_(host, non_blocking=True)
            torch.cuda.synchronize(b)
            t1 = time.time()
            bad = bool((bufs[b] != refs[b]).any().item())
            if bad:
                errors += 1
                log("!!! DATA CORRUPTION host-staged pair %d->%d" % (a, b))
            log("iter %d pair %d->%d  %.2f GB/s (%.3fs)  verify %s"
                % (it, a, b, args.buf_gib / max(t1 - t0, 1e-9), t1 - t0,
                   "MISMATCH" if bad else "ok"))

    dur = time.time() - t_begin
    log("=== PHASE host done: %d iterations in %.1fs, errors=%d ===" % (it, dur, errors))
    return {"iterations": it, "duration_s": round(dur, 1), "errors": errors}


def phase_single(args, gpus: list[int]) -> dict:
    """Per-GPU local HBM copy loop — no PCIe traffic at all."""
    import torch

    log("=== PHASE single: %d GPUs, local HBM copy (no PCIe) ===" % len(gpus))
    keeps = [fill_device(i, int(args.reserve_gib * GB)) for i in gpus]

    n = int(args.buf_gib * GB) // 4
    refs = [torch.arange(n, dtype=torch.int32, device=i) for i in gpus]
    bufs = [torch.empty(n, dtype=torch.int32, device=i) for i in gpus]
    for i in gpus:
        torch.cuda.synchronize(i)

    it = 0
    t_begin = time.time()
    errors = 0
    while _keep_going(args, it, t_begin):
        it += 1
        for i in gpus:
            t0 = time.time()
            bufs[i].copy_(refs[i], non_blocking=True)
            torch.cuda.synchronize(i)
            t1 = time.time()
            bad = bool((bufs[i] != refs[i]).any().item())
            if bad:
                errors += 1
                log("!!! DATA CORRUPTION single GPU%d" % i)
            log("iter %d GPU%d  %.2f GB/s HBM (%.3fs)  verify %s"
                % (it, i, args.buf_gib / max(t1 - t0, 1e-9), t1 - t0,
                   "MISMATCH" if bad else "ok"))

    dur = time.time() - t_begin
    log("=== PHASE single done: %d iterations in %.1fs, errors=%d ===" % (it, dur, errors))
    return {"iterations": it, "duration_s": round(dur, 1), "errors": errors}


def _nccl_worker(rank: int, world_size: int, args) -> None:
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    keep = fill_device(rank, int(args.reserve_gib * GB))
    n = int(args.nccl_mib * (1 << 20)) // 2
    t = torch.ones(n, dtype=torch.bfloat16, device=rank)
    log("rank %d up on %s, tensor %.1f MiB, filled %.1f GiB"
        % (rank, torch.cuda.get_device_name(rank), n * 2 / (1 << 20),
           sum(x.numel() for x in keep) / GB))
    it = 0
    t_begin = time.time()
    while _keep_going(args, it, t_begin):
        it += 1
        t0 = time.time()
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        t1 = time.time()
        if rank == 0:
            log("nccl iter %d all_reduce %.1f MiB in %.4fs (%.2f GB/s)"
                % (it, n * 2 / (1 << 20), t1 - t0, (n * 2) / max(t1 - t0, 1e-9) / 1e9))
    dist.barrier()
    dist.destroy_process_group()


def phase_nccl(args, gpus: list[int]) -> dict:
    """NCCL all_reduce across all GPUs — the pattern vLLM TP=N uses."""
    import torch.multiprocessing as mp

    log("=== PHASE nccl: %d-rank all_reduce ===" % len(gpus))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29533")
    t0 = time.time()
    mp.spawn(_nccl_worker, args=(len(gpus), args), nprocs=len(gpus), join=True)
    dur = time.time() - t0
    log("=== PHASE nccl done in %.1fs ===" % dur)
    return {"duration_s": round(dur, 1)}


def _cpu_burn(stop_event) -> None:
    """Busy loop on one core until stop_event is set (multiprocessing.Event)."""
    x = 0.0
    while not stop_event.is_set():
        for _ in range(100000):
            x = x * 1.0000001 + 0.0000001
    _ = x


def phase_system(args, gpus: list[int]) -> dict:
    """P2P + CPU + memory + NVMe load at the same time."""
    import multiprocessing as mp

    log("=== PHASE system: p2p + CPU + memory + NVMe ===")
    stop = mp.Event()
    procs = []
    for _ in range(max(1, (os.cpu_count() or 4) // 2)):
        p = mp.Process(target=_cpu_burn, args=(stop,), daemon=True)
        p.start()
        procs.append(p)

    # NVMe write in a background thread
    nvme_path = args.nvme_path or "/tmp/p2p-stress-nvme.bin"
    nvme_size = int(args.nvme_gib * GB)

    def nvme_writer() -> None:
        try:
            with open(nvme_path, "wb") as f:
                chunk = b"\xAB" * (1 << 20)
                written = 0
                while written < nvme_size and not stop.is_set():
                    f.write(chunk)
                    written += len(chunk)
                f.flush()
                os.fsync(f.fileno())
        except Exception as e:
            log("nvme writer: %s" % e)

    nvme_thread = threading.Thread(target=nvme_writer, daemon=True)
    nvme_thread.start()

    try:
        result = phase_p2p(args, gpus)
    finally:
        stop.set()
        for p in procs:
            p.join(timeout=2)
        nvme_thread.join(timeout=5)
        try:
            os.unlink(nvme_path)
        except Exception:
            pass
    log("=== PHASE system done ===")
    return result


# --------------------------------------------------------------------------- #
# Programmatic entry point (used by gpu_stress.py)
# --------------------------------------------------------------------------- #
def run_p2p(gpu_ids: list[int], duration: float, buf_gib: float = 4.0,
            reserve_gib: float = 20.0, log_path: str | None = None,
            monitors: bool = True) -> dict:
    """Run the p2p phase programmatically and return the result dict.

    Used by gpu_stress.py so every burn run also exercises the PCIe peer
    path.  Starts the same monitors as the CLI and folds their counters into
    the returned dict.
    """
    import argparse

    if log_path:
        set_log_path(log_path)
    base = log_path or "p2p-stress.log"

    gpus = detect_gpus()
    by_index = {g["index"]: g for g in gpus}
    devices: list[tuple[str, str]] = []
    for i in gpu_ids:
        g = by_index.get(i)
        if g and g["bdf"]:
            devices.append((f"gpu{i}", g["bdf"]))
        if g and g["root_port"]:
            devices.append((f"rp{i}", g["root_port"]))

    mons: list = []
    if monitors:
        if devices:
            m = AerMonitor(devices, base.replace(".log", "-aer.log"))
            m.start()
            mons.append(m)
        m = KernelMonitor(base.replace(".log", "-kernel.log"))
        m.start()
        mons.append(m)
        m = BmcMonitor(base.replace(".log", "-bmc.log"))
        m.start()
        mons.append(m)
        m = LinkMonitor(devices, base.replace(".log", "-link.log"))
        m.start()
        mons.append(m)

    ns = argparse.Namespace(reserve_gib=reserve_gib, buf_gib=buf_gib,
                            iterations=0, duration=duration)
    try:
        result = phase_p2p(ns, list(gpu_ids))
    finally:
        for m in mons:
            m.stop_event.set()
        for m in mons:
            m.join(timeout=3)

    result["aer_events"] = sum(
        getattr(m, "events", 0) for m in mons if isinstance(m, AerMonitor))
    result["xid_events"] = sum(
        getattr(m, "xid_events", 0) for m in mons if isinstance(m, KernelMonitor))
    result["gpu_events"] = sum(
        getattr(m, "gpu_events", 0) for m in mons if isinstance(m, KernelMonitor))
    result["bmc_faults"] = sum(
        getattr(m, "faults", 0) for m in mons if isinstance(m, BmcMonitor))
    return result


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", default="all",
                   choices=["p2p", "host", "single", "nccl", "system", "all"])
    p.add_argument("--reserve-gib", type=float, default=20.0,
                   help="VRAM to leave free on each GPU (default 20)")
    p.add_argument("--buf-gib", type=float, default=4.0,
                   help="buffer size per direction in GiB (default 4)")
    p.add_argument("--nccl-mib", type=float, default=512.0,
                   help="NCCL tensor size in MiB (default 512)")
    p.add_argument("--nvme-gib", type=float, default=16.0,
                   help="NVMe write size in GiB for the system phase (default 16)")
    p.add_argument("--nvme-path", default="",
                   help="path for the NVMe write (default /tmp/p2p-stress-nvme.bin)")
    p.add_argument("--iterations", type=int, default=0,
                   help="stop after N iterations (0 = use --duration)")
    p.add_argument("--duration", type=float, default=0.0,
                   help="seconds per phase (0 = run until --iterations)")
    p.add_argument("--one-way", action="store_true",
                   help="p2p: only a->b, no simultaneous reverse copy")
    p.add_argument("--json", default="",
                   help="write the run summary as JSON to this path")
    p.add_argument("--log", default="",
                   help="log file path (default p2p-stress-<stamp>.log)")
    p.add_argument("--no-monitors", action="store_true",
                   help="disable the AER / kernel / BMC / link monitors")
    args = p.parse_args(argv)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    log_path = args.log or f"p2p-stress-{stamp}.log"
    set_log_path(log_path)

    import torch

    log("=" * 70)
    log("start mode=%s reserve=%.1fGiB buf=%.1fGiB iters=%d duration=%.0fs"
        % (args.mode, args.reserve_gib, args.buf_gib, args.iterations, args.duration))
    log("torch=%s cuda=%s hip=%s devices=%d"
        % (torch.__version__, torch.version.cuda, torch.version.hip,
           torch.cuda.device_count()))

    gpus = detect_gpus()
    for g in gpus:
        log("  GPU%d %s serial=%s bdf=%s root_port=%s"
            % (g["index"], g["name"], g["serial"], g["bdf"], g["root_port"]))

    topo = detect_topology()
    log("topology:\n" + topo)
    log("nvlink=%s" % is_nvlink(topo))

    n = len(gpus)
    if n == 0:
        log("ABORT: no GPUs visible")
        return 2
    if args.mode in ("p2p", "host", "nccl", "system", "all") and n < 2:
        log("ABORT: mode %s needs at least 2 GPUs, got %d" % (args.mode, n))
        return 2

    # Start monitors
    monitors = []
    if not args.no_monitors:
        devices = []
        for g in gpus:
            if g["bdf"]:
                devices.append((f"gpu{g['index']}", g["bdf"]))
            if g["root_port"]:
                devices.append((f"rp{g['index']}", g["root_port"]))
        if devices:
            m = AerMonitor(devices, log_path.replace(".log", "-aer.log"))
            m.start()
            monitors.append(m)
        m = KernelMonitor(log_path.replace(".log", "-kernel.log"))
        m.start()
        monitors.append(m)
        m = BmcMonitor(log_path.replace(".log", "-bmc.log"))
        m.start()
        monitors.append(m)
        m = LinkMonitor(devices, log_path.replace(".log", "-link.log"))
        m.start()
        monitors.append(m)

    gpu_ids = [g["index"] for g in gpus]
    phases: dict = {}
    rc = 0
    try:
        if args.mode in ("p2p", "all"):
            phases["p2p"] = phase_p2p(args, gpu_ids)
            torch.cuda.empty_cache()
        if args.mode in ("host", "all"):
            phases["host"] = phase_host(args, gpu_ids)
            torch.cuda.empty_cache()
        if args.mode in ("single", "all"):
            phases["single"] = phase_single(args, gpu_ids)
            torch.cuda.empty_cache()
        if args.mode in ("nccl", "all"):
            phases["nccl"] = phase_nccl(args, gpu_ids)
        if args.mode == "system":
            phases["system"] = phase_system(args, gpu_ids)
    except Exception:
        log("EXCEPTION:\n" + traceback.format_exc())
        rc = 1
    finally:
        for m in monitors:
            m.stop_event.set()
        for m in monitors:
            m.join(timeout=3)

    # Collect monitor results
    aer_events = sum(getattr(m, "events", 0) for m in monitors if isinstance(m, AerMonitor))
    xid_events = sum(getattr(m, "xid_events", 0) for m in monitors if isinstance(m, KernelMonitor))
    gpu_events = sum(getattr(m, "gpu_events", 0) for m in monitors if isinstance(m, KernelMonitor))
    bmc_faults = sum(getattr(m, "faults", 0) for m in monitors if isinstance(m, BmcMonitor))

    errors = sum(p.get("errors", 0) for p in phases.values())
    if errors or xid_events or gpu_events or bmc_faults:
        rc = 1

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hostname": socket.gethostname(),
        "vendor": "AMD" if torch.version.hip else "NVIDIA",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "hip": torch.version.hip,
        "gpu_count": n,
        "gpus": gpus,
        "topology": topo,
        "nvlink": is_nvlink(topo),
        "xgmi": is_xgmi(topo),
        "phases": phases,
        "monitors": {
            "aer_events": aer_events,
            "xid_events": xid_events,
            "gpu_events": gpu_events,
            "bmc_faults": bmc_faults,
        },
        "pass": rc == 0,
    }
    if args.json:
        with open(args.json, "w") as f:
            json.dump(summary, f, indent=2)
        log("wrote %s" % args.json)

    log("=== SUMMARY: pass=%s errors=%d xid=%d gpu_events=%d aer=%d bmc_faults=%d ==="
        % (rc == 0, errors, xid_events, gpu_events, aer_events, bmc_faults))
    return rc


if __name__ == "__main__":
    sys.exit(main())
