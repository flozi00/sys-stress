# PCIe / interconnect stress test

Auto-detects the GPU topology of a machine and stresses every data path that
can fail — the peer-to-peer path between GPUs, the host-staged control path,
the local HBM path, NCCL, and a combined system load.

Built from a real field case: two H200 NVL cards on an AMD EPYC platform
locked up the host under PCIe peer-to-peer traffic (AER `RxErr` + `BadTLP`,
Xid 95/154, hard power loss).  The harness reproduces that traffic in
seconds, verifies the data every iteration, and records the evidence a hard
lockup leaves behind.

## What it does

| Phase | Traffic | What it proves |
|-------|---------|----------------|
| `p2p` | full-duplex peer copies between **every** GPU pair | the direct GPU↔GPU path (PCIe P2P / NVLink) |
| `host` | same data volume staged through host memory | control: no peer traffic, same volume |
| `single` | per-GPU local HBM copy | no PCIe traffic at all |
| `nccl` | NCCL `all_reduce` across all GPUs | the pattern vLLM TP=N uses |
| `system` | `p2p` + CPU burn + NVMe write | combined load |
| `all` | `p2p`, `host`, `single`, `nccl` | full sweep |

Every iteration is **verified** (element-wise compare against a deterministic
pattern) — silent corruption and a hard crash are different bugs and the
harness tells them apart.

## Auto-detection

* GPU count, name, serial, PCI bus ID and root port from `torch` + `nvidia-smi`
  (NVIDIA) or the KFD topology in `/sys/class/kfd` (AMD) + `/sys/bus/pci/devices`.
* Topology from `nvidia-smi topo -m` (NVLink vs PCIe / `NODE`), `amd-smi topo`
  / `rocm-smi --showtopo` (xGMI vs PCIe), or a sysfs PCIe summary as fallback.
* Peer-access capability (`torch.cuda.can_device_access_peer`) is logged per
  pair, so a slow result can be told apart from a host-staged copy.
* With fewer than 2 GPUs the P2P phases are skipped with a clear message
  (exit code 2); `single` still runs.

## Monitors

While a phase runs, background threads record:

| Monitor | Source | What it catches |
|---------|--------|-----------------|
| **AER** | `setpci -s <bdf> 1bc.l 1c8.l 1c4.l` at 1 Hz | corrected/uncorrected PCIe errors on every GPU and root port |
| **Kernel** | `journalctl -k -f` (or `dmesg -w`) | `NVRM: Xid`, amdgpu GPU resets / ring timeouts / page faults, `AER: aer_status` |
| **BMC** | `ipmitool sdr` every 2 s | power, temperature, PSU faults |
| **Link** | `lspci -vv` every 5 s | link speed/width, replay counters, amdgpu `pcie_bw` / busy % |

Every log line is `fsync`'ed, so the last record survives a hard power loss.
The AER and kernel monitors need root on the host (or `--privileged` inside a
container); without it they log that they are blind instead of failing.

## Quick start

```bash
export SYS_STRESS_HOST=user@host          # never committed
./run_remote.sh p2p --duration 600        # 10 min of peer-to-peer stress
./run_remote.sh all --duration 300        # full sweep
./run_remote.sh system --duration 600     # p2p + CPU + NVMe
```

Bare metal (needs a CUDA PyTorch install, see `../bench/bootstrap_remote.sh`):

```bash
python3 p2p_stress.py --mode p2p --duration 600
python3 p2p_stress.py --mode all --duration 300 --json result.json
```

## Options

```
--mode {p2p,host,single,nccl,system,all}   phase to run (default: all)
--reserve-gib FLOAT    VRAM left free on each GPU (default 20)
--buf-gib FLOAT        buffer size per direction in GiB (default 4)
--nccl-mib FLOAT       NCCL tensor size in MiB (default 512)
--nvme-gib FLOAT       NVMe write size in GiB for the system phase (default 16)
--nvme-path PATH       path for the NVMe write (default /tmp/p2p-stress-nvme.bin)
--iterations N         stop after N iterations (0 = use --duration)
--duration SECONDS     seconds per phase (0 = run until --iterations)
--one-way              p2p: only a->b, no simultaneous reverse copy
--json PATH            write the run summary as JSON
--log PATH             log file path (default p2p-stress-<stamp>.log)
--no-monitors          disable the AER / kernel / BMC / link monitors
```

## Exit status

| Code | Meaning |
|------|---------|
| 0 | all phases passed, no data corruption, no Xid / BMC fault |
| 1 | data corruption, Xid, or a BMC fault was seen |
| 2 | not enough GPUs for the requested phase |

## Reading the result

A healthy run looks like:

```
=== PHASE p2p done: 3501 iterations in 600.1s, errors=0 ===
=== SUMMARY: pass=True errors=0 xid=0 aer=30 bmc_faults=0 ===
```

`aer_events` counts corrected PCIe errors (RxErr / BadTLP).  A handful per
10 minutes at full bandwidth is **within** the PCIe Gen5 spec (BER ≤ 1e-12)
and is not a fault by itself.  What matters is:

* `errors > 0` — data corruption (silent or not)
* `xid_events > 0` — the driver saw a GPU fault
* the host dying mid-run — the log ends mid-line and the JSON is missing

## Requirements

* Linux with an NVIDIA driver and `nvidia-smi`
* PyTorch with CUDA (the `bench/bootstrap_remote.sh` venv works)
* `setpci`, `lspci`, `journalctl` (root for the AER monitor)
* `ipmitool` (optional, for the BMC monitor)
