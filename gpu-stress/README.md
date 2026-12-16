# GPU stress test

A single, vendor neutral GPU burn / soak test that stresses **both** the
memory subsystem (memory bandwidth) and the **computation cores** (tensor +
FP32 ALUs) of every visible GPU.

The default `torch` backend does the heavy work with pure PyTorch ops
(BF16 GEMMs on the tensor/matrix cores fused with FP32 ALU work and device
memory copies), replayed from CUDA graphs on several streams per GPU — no
compiler toolchain needed, so it runs anywhere a GPU PyTorch build runs and
reaches the card power limit (proven **~1290/1300 W on NVIDIA GB300**).
Optional [Triton](https://github.com/triton-lang/triton) and
[Helion](https://github.com/pytorch/helion) backends keep the exact same
test portable across NVIDIA (CUDA) and AMD (ROCm) GPUs where a working
Triton/gcc toolchain exists. This replaces the old CUDA-only `gpu_burn`
implementation.

## What it does

Each iteration replays CUDA graphs of fused BF16 matrix multiplies, FP32
elementwise work and device-to-device copies on every selected GPU —
driving tensor cores, ALUs and HBM together. Reports estimated **TFLOP/s**
and **GB/s**. (The legacy `triton` backend instead runs a register bound
FMA loop + streaming copy in two phases; `helion` runs an autotuned
matmul instead of the FMA loop.)

The compute phase is **self checking**: the op chain is a pure function of
its inputs, so all workers are seeded with identical inputs and every later
iteration is compared against a reference checksum. Any mismatch (caused by
overheating, an unstable overclock or faulty hardware) is counted and logged
as an error, just like the classic `gpu_burn`.

### Automatic PCIe peer-to-peer phase (multi-GPU)

On a machine with two or more GPUs the burn is followed automatically by a
PCIe peer-to-peer stress phase (`p2p-stress/p2p_stress.py`): full-duplex
copies between every GPU pair, verified every iteration, while the PCIe AER
registers, kernel Xid, BMC and link state are monitored.  No extra command is
needed — `gpu_stress.py --duration 2h` runs it after the burn.

It catches the failure mode a pure compute burn misses: a host that locks up
or corrupts data under GPU↔GPU traffic (AER `RxErr`/`BadTLP`, Xid 95/154,
hard power loss).  A data mismatch, an Xid or a BMC fault fails the run
(exit code 1).  Disable with `--no-p2p`, tune with `--p2p-duration` (default
60 s) and `--p2p-buf-gib` (default 4 GiB).  The phase is skipped when fewer
than two GPUs are selected.

## Metrics explained

| Metric | Unit | What it measures |
|--------|------|------------------|
| **compute** | TFLOP/s | Tera floating-point operations per second (GEMM + ALU FLOPs per graph replay; triton backend: 4 FLOPs per element per FMA iteration). |
| **mem** | GB/s | Achieved device memory bandwidth (read + write) from the in-graph device copies (triton backend: streaming copy kernel). |
| **errors** | count | Number of checksum mismatches detected by the self-check. 0 = clean run. |
| **iterations** | count | How many complete graph-replay cycles completed during the run. |

Progress is logged to stdout at `--log-interval` seconds (default 10) and to a
full-system SMI snapshot (temperature, power, utilisation) at
`--monitor-interval` seconds (default 30).

## Maximum power & maximum throughput

The default backend is the **FP8 burn** (`auto` → `fp8` on Hopper/Blackwell,
else `torch`): CUDA-graph replay of `_scaled_mm` FP8 GEMMs mixed 5:1 with BF16
GEMMs plus FP32→BF16 conversions and an HBM copy phase, on several streams
per GPU. At startup it **autotunes**:

- the GEMM matrix dimension — it sweeps every candidate that fits the
  free-VRAM budget (16384…2048), captures a short CUDA graph per candidate
  and keeps the empirically fastest one (the same idea as Helion's matmul
  autotuning, at the shape level), and
- the memory-phase buffer size, scaled to the VRAM left over.

Measured on NVIDIA GB300 (DGX Station, 1300 W): autotune selects 8192²
(2791 TFLOP/s in-tune), sustains **~2600 TFLOP/s at 1294 W ≈ 99.6 % of the
power limit** with 0 errors; a pure `_scaled_mm` probe on the same host
reaches 3588 TFLOP/s (76 % of the 5 PF FP8 dense datasheet figure at the
1300 W/77 °C operating point).

Measured on an **HGX B300 (8× B300 SXM6 AC, 1100 W cap)**: 2286–2366 TFLOP/s
sustained per GPU at **1090–1092 W of 1100 W (99.1–99.3 %)**, 6.04–6.10 TB/s
HBM copy (78.5–79.2 % of the 7.7 TB/s datasheet peak), 65–72 °C, 0 errors —
**8729 W of 8800 W (99.2 %) across all eight GPUs** with `--burn-dim 16384`.
`--gemm-mix 6:0` (pure FP8) reaches 2645–2781 TFLOP/s at the same power, and
the NVLink fabric moves 758–761 GB/s per pair in every direction. See
[`docs/8-gpu-dgx-hgx-stress.md`](../docs/8-gpu-dgx-hgx-stress.md) for the full
8-GPU runbook (fabric manager, error 802, acceptance gates).

Tune it with `--burn-streams`, `--burn-replays`, `--mem-fraction`.
Buffers auto-shrink to fit free VRAM (it also runs alongside a loaded
inference server — verified at ~1000 TFLOP/s in 5 GB of free VRAM).

### Power reporting and the power gate

Every worker samples its GPU through NVML (0.25 s interval) and reports the
**sustained compute-phase power** next to the throughput — ramp excluded, so
the number is the power point the card actually held:

```
[GPU 0] backend=fp8 | iterations=11530 | compute=2280 TFLOP/s sustained (best 2854) | mem=6133 GB/s sustained (best 6347) | errors=0
    power: sustained 1088 W of 1100 W (98.9%) | peak 1093 W | 71 C | SM 1172 MHz | util 100%
    bandwidth: 79.6% of the 7700 GB/s datasheet HBM peak
system: sustained GPU power 8690 W of 8800 W (98.8%) across 8 GPUs
```

`--min-power-fraction 0.95` turns that into an acceptance criterion: the run
exits non-zero when any card stays below 95 % of its power limit, which is the
difference between "the test ran" and "the card was actually stressed".

```bash
python3 gpu_stress.py --duration 2h            # autotuned fp8 burn
python3 gpu_stress.py --duration 2h --compute-backend torch   # bf16 burn
python3 gpu_stress.py --duration 2h --min-power-fraction 0.95 # burn-in gate
```

### Legacy backends: triton / helion (optional)

The backend is selected with `--compute-backend {auto,torch,triton,helion}`
(default `auto` = `torch`). `triton` runs the original FMA-loop + copy
kernels; `helion` autotunes a matmul compute phase instead of the FMA loop.
Both need a working Triton/gcc toolchain (and `pip install helion` for the
latter; autotuning may take several minutes on the first run). Helion works
on NVIDIA (CUDA) and AMD (ROCm) alike.

```bash
pip install helion
python3 gpu_stress.py --duration 2h --compute-backend helion
```

## Quick start (Docker)

### NVIDIA

```bash
docker build -f gpu-stress/Dockerfile.nvidia -t gpu-stress .

# stress all GPUs for 2 hours, writing logs to ./stress-logs
docker run --rm --gpus all \
    -v "$PWD/stress-logs:/workspace/gpu-stress/stress-logs" \
    gpu-stress --duration 2h
```

### AMD

```bash
docker build -f gpu-stress/Dockerfile.rocm -t gpu-stress-rocm .

docker run --rm \
    --device=/dev/kfd --device=/dev/dri \
    --security-opt seccomp=unconfined --group-add video \
    -v "$PWD/stress-logs:/workspace/gpu-stress/stress-logs" \
    gpu-stress-rocm --duration 2h
```

> **AMD driver note:** The host needs the `amdgpu` kernel driver loaded and
> `/dev/kfd` + `/dev/dri` present. Run `amd/install.sh` to install the
> AMDGPU DKMS driver + ROCm and build the image. The `amdgpu.dc=0` modprobe
> option is set by the install script to avoid a display-core divide-by-zero
> on headless cards — a reboot is required after the first install.

## Quick start (bare metal)

Requires a GPU enabled PyTorch install (see `requirements.txt`). Triton is
only needed for the legacy `triton`/`helion` backends.

```bash
python3 gpu_stress.py --duration 30m
```

## Duration / time configuration

The `--duration` / `-t` flag controls how long the stress test runs.  It accepts
a bare number (seconds) or a value with unit suffixes:

| Example | Meaning |
|--------|---------|
| `--duration 120` | 120 seconds |
| `--duration 30m` | 30 minutes |
| `--duration 2h` | 2 hours |
| `--duration 3d` | 3 days |
| `--duration 1h30m` | 1 hour 30 minutes (compound) |

The test runs until the duration elapses, then reports a summary and exits with
status `0` (all GPUs passed) or non-zero (mismatches or worker failures
detected).

## Options

```
-t, --duration          How long to run. Seconds or units: 90, 30m, 2h, 3d, 1h30m (default: 120)
-m, --mem-fraction      Fraction of free GPU memory to allocate (default: 0.8)
    --compute-backend   Compute kernel backend: auto, torch, fp8, triton, helion (default: auto = fp8 when _scaled_mm works, else torch)
    --burn-streams      Parallel CUDA streams per GPU for the torch/fp8 backends (default: 4)
    --burn-replays      GEMM+ALU+copy replays per CUDA graph (default: 20)
    --gemm-mix          fp8:bf16 GEMM ratio for the fp8 backend (default: 5:1; 6:0 = pure fp8,
                        ~16 % more TFLOP/s at the same power)
    --json PATH         write the run summary as JSON (per-GPU power, throughput, bandwidth,
                        errors) — report.py --stress embeds it in the PDF as a proof page
    --autotune-timeout  Seconds a single autotune candidate (or a burn iteration) may take before
                        the run aborts with a clear message (default: 120). A hung CUDA call cannot
                        be interrupted from Python, so a watchdog is the only way to fail loudly
                        instead of spinning at 100 % utilisation forever
    --burn-dim          force the GEMM dim instead of autotuning it (0 = autotune). A large dim
                        (e.g. 16384) draws more power; a small one can win the autotune at boost
                        clocks and then leave 2-3 % of the power budget unused
    --compute-iters     Inner FMA-loop iterations per launch, higher = more compute bound. Triton backend only (default: 2048)
    --block-size        Triton block size in elements. Triton backend only (default: 1024)
    --devices           Comma separated GPU indices, or 'all' (default: all)
    --log-interval      Seconds between per-GPU progress lines (default: 10)
    --monitor-interval  Seconds between full-system nvidia-smi/rocm-smi snapshots (default: 30)
    --log-dir           Directory for the run log file (default: stress-logs)
    --no-error-check    Disable the compute self-check
    --min-power-fraction  Fail the run when a GPU's sustained compute-phase power stays below
                        this fraction of its power limit, e.g. 0.95 (default: 0 = off)
    --single-process    Stress all GPUs from threads of one process (debug only; multi-GPU
                        runs use one process per GPU because CUDA graph capture is not
                        thread-safe)
    --no-monitor        Disable the periodic full-system SMI snapshot
    --no-p2p            Skip the automatic PCIe peer-to-peer phase (multi-GPU)
    --p2p-duration      Seconds for the PCIe peer-to-peer phase (default: 60)
    --p2p-buf-gib       Buffer size per direction in GiB for the PCIe phase (default: 4)
```

## All 8 GPUs of a DGX / HGX node

Multi-GPU runs start **one worker process per GPU** automatically — CUDA graph
capture is not safe across threads, and a single-process 8-GPU run dies with
`CUDA_ERROR_ILLEGAL_STATE` on seven of the eight cards.

On an NVSwitch baseboard the GPUs must first register with the NVLink fabric,
otherwise every CUDA call fails with `Error 802: system not yet initialized`
even though `nvidia-smi` looks fine. That needs the Fabric Manager **and** the
NVLink Subnet Manager (`nvlsm`) plus `ib_umad`.

Full runbook, expected numbers and troubleshooting:
[`docs/8-gpu-dgx-hgx-stress.md`](../docs/8-gpu-dgx-hgx-stress.md).

```bash
# 8-GPU burn-in acceptance run: fails unless every card holds >=95 % of its power limit
python3 gpu_stress.py --duration 2h --burn-dim 16384 --min-power-fraction 0.95
```

### Known driver deadlock: concurrent bf16 graph replay on sm_120

On the RTX PRO 6000 Blackwell (sm_120) replaying several captured bf16 cuBLAS
graphs **concurrently** deadlocks the driver at some matrix dims — dim 6144
hangs forever while the GPU spins at 100 % utilisation and no error is raised.
The same graphs replay fine one stream at a time, and dim 8192/16384 replay
fine concurrently. The autotune therefore benchmarks candidates sequentially
(one stream at a time), which ranks them identically and cannot deadlock, and
both burn loops carry a stall watchdog so a hang aborts with a message instead
of running forever. If you pin `--burn-dim`, prefer 8192 or 16384 on sm_120.

`--burn-dim 16384` pins the GEMM size instead of autotuning it: the autotune
maximises TFLOP/s at boost clocks and can pick a small GEMM that then draws
2-3 % less power. Pinned, all eight cards sit at 99.2 % of the node's 8.8 kW
budget instead of 98.3 %.

## Examples

```bash
# 60-second smoke test
python3 gpu_stress.py --duration 60

# Overnight soak test on all GPUs
python3 gpu_stress.py --duration 12h

# Multi-day cooling validation on GPUs 0 and 1
python3 gpu_stress.py --duration 3d --devices 0,1

# Maximum compute pressure (torch backend, alongside a loaded server)
python3 gpu_stress.py --duration 1h --mem-fraction 0.9 --burn-streams 6

# Legacy triton backend with maximum compute pressure
python3 gpu_stress.py --duration 1h --compute-backend triton --compute-iters 4096 --mem-fraction 0.9

# Pure compute, skip the self-check (slightly faster)
python3 gpu_stress.py --duration 1h --no-error-check
```

The process exits with status `0` when every GPU passes, and non-zero if any
compute mismatch or worker failure was detected.