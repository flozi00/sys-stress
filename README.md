# System Stress tests


## Getting started

`git clone https://github.com/flozi00/sys-stress.git`

`cd sys-stress`

### Nvidia

1. `cd nvidia`
2. `sudo bash install.sh` — resolves the newest open driver from the
   graphics-drivers PPA, the newest CUDA toolkit and the newest
   `nvcr.io/nvidia/pytorch` tag, then builds the `gpu-stress` image.
3. `nvidia-smi`
4. `docker run --rm --privileged --gpus all -v "$PWD/stress-logs:/workspace/gpu-stress/stress-logs" gpu-stress --duration 2h`

### AMD

1. `cd amd`
2. `sudo bash install.sh` — resolves the newest ROCm / amdgpu-dkms release on
   repo.radeon.com, installs the DKMS driver + `rocm-smi`/`amd-smi`, Docker,
   and builds `gpu-stress-rocm` from the newest `rocm/pytorch` tag that matches
   the installed ROCm version.
3. Reboot if the script reports that the old `amdgpu` module was still in use
   (the script reloads it when it can, so a host that booted with a too-old
   in-tree driver — `Fatal error during GPU init` on MI350P with a 6.8 kernel —
   usually comes up without a reboot).
4. `rocm-smi` (or `amd-smi monitor`)
5. `docker run --rm --privileged --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined --group-add video --group-add render -v "$PWD/stress-logs:/workspace/gpu-stress/stress-logs" gpu-stress-rocm --duration 2h`

`--privileged` is what enables the PCIe AER (`setpci`) and kernel-log monitors
of the PCIe phase; without it the burn and the peer-to-peer copies still run,
but those monitors are blind.  On AMD the power / clock / temperature /
utilisation telemetry comes from the `amdgpu` sysfs attributes (no NVML), so
the power gate (`--min-power-fraction`) works on both vendors.

### GPU stress test (NVIDIA + AMD)

A single universal stress test that hammers memory bandwidth, the computation
cores and the PCIe / peer-to-peer path of every GPU, works on NVIDIA (CUDA) and
AMD (ROCm), and is designed for multi-hour / multi-day cooling and stability
soak tests with a configurable runtime and a nice system-stress log.

Each iteration measures two metrics per GPU:

| Metric | Unit | What it measures |
|--------|------|------------------|
| **compute** | TFLOP/s | GEMM / FMA throughput (bf16 or fp8 tensor cores, fp32 ALU). |
| **mem** | GB/s | Device memory bandwidth (read + write) from the streaming copy. |

The compute phase is self checking — any mismatch under load (overheating,
unstable overclock, faulty hardware) is counted and logged as an error.  After
the burn, multi-GPU machines automatically run the PCIe peer-to-peer phase
(`--no-p2p` to skip it).

See [`gpu-stress/README.md`](gpu-stress/README.md) for full options, the
duration / time format (`30m`, `2h`, `3d`, …), and bare-metal instructions.

Running **all 8 GPUs of a DGX / HGX node** (NVSwitch fabric, Fabric Manager,
error 802, power acceptance gate) is documented in
[`docs/8-gpu-dgx-hgx-stress.md`](docs/8-gpu-dgx-hgx-stress.md).

Serving a frontier MoE model on the same node — DeepSeek-V4.1-Flash-1017,
476 GiB of weights, TP8 + EP8, DSpark speculative decoding, everything on a
dedicated NVMe partition — is documented in
[`docs/deepseek-v4.1-flash-b300.md`](docs/deepseek-v4.1-flash-b300.md).

### Hardware benchmarks (FLOPS, bandwidth, interconnect)

`gpu-stress` answers "does it stay stable for days?".  [`bench/`](bench/README.md)
answers "how fast is it, really?" — HBM/GDDR bandwidth (read, write, copy,
triad), GEMM peak per precision (fp32, tf32, bf16, fp16, fp8, fp4), host↔device
bandwidth (NVLink-C2C or PCIe), P2P copies, CPU STREAM, and the power/clock
point each number was measured at.

### PCIe / interconnect stress test

[`p2p-stress/`](p2p-stress/README.md) auto-detects the GPU topology and
stresses every data path that can fail: peer-to-peer copies between every GPU
pair, the host-staged control path, local HBM, NCCL all_reduce, and a combined
system load.  It verifies the data every iteration and records the PCIe AER
registers, kernel Xid and BMC state while it runs — built from a real field
case where two H200 NVL cards locked up the host under PCIe P2P traffic.

```bash
export SYS_STRESS_HOST=user@host   # never committed
cd p2p-stress
./run_remote.sh p2p --duration 600
./run_remote.sh all --duration 300
```

```bash
export SYS_STRESS_HOST=user@host   # never committed
cd bench
./bootstrap_remote.sh              # one-time: uv + venv + torch
./run_remote.sh all                # full report into ./results/
./run_remote.sh --pdf all          # same, plus a PDF report
```

The target host is read from `SYS_STRESS_HOST` only; no hostnames, IPs or
credentials live in this repository.