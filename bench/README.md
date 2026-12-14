# Hardware benchmark suite (FLOPS, bandwidth, interconnect)

Measures what a GPU node actually delivers — not what the datasheet promises:

| Area | What is measured |
|------|------------------|
| **HBM / GDDR** | read, write, copy and triad (2R+1W) bandwidth in GB/s |
| **Compute** | GEMM throughput in TFLOP/s for fp32, tf32, bf16, fp16, fp8 (e4m3) and fp4 (nvfp4) |
| **Host ↔ device** | pinned-memory H2D / D2H bandwidth (NVLink-C2C on Grace systems, PCIe otherwise) |
| **Device ↔ device** | P2P copy bandwidth between every GPU pair |
| **CPU** | STREAM triad bandwidth and fp32 BLAS GFLOPS |
| **Power** | average/max power, temperature, SM clock and utilisation sampled during the run |

Every case is warmed up, repeated, and reported as *best* plus *median* (best
is the least noisy estimate on a shared machine).  Achieved values are printed
next to the datasheet peak where NVIDIA publishes one, so a report immediately
shows whether a card is healthy or throttled.

## Requirements

* Linux with an NVIDIA driver and `nvidia-smi`
* PyTorch with CUDA (the bootstrap script installs the CUDA 13 build)
* No root, no Docker, no compiler toolchain

## Quick start

The target host is **never** stored in this repository.  Export it per session:

```bash
export SYS_STRESS_HOST=user@host          # ssh target
./bootstrap_remote.sh                     # one-time: uv + venv + torch
./run_remote.sh all                       # full suite, JSON into ./results/
./run_remote.sh --pdf all                 # same, plus a PDF report
```

`run_remote.sh` rsyncs this directory to `~/sys-stress-bench` on the target,
runs `bench.py` there and copies the JSON report back into `./results/`
(git-ignored).

Optional environment variables:

| Variable | Default | Meaning |
|----------|---------|---------|
| `SYS_STRESS_HOST` | *(required)* | ssh target, e.g. `user@host` |
| `SYS_STRESS_REMOTE_DIR` | `sys-stress-bench` | working directory on the target |
| `SYS_STRESS_PYTHON` | `~/bench-venv/bin/python` | interpreter on the target |
| `SYS_STRESS_TORCH_INDEX` | `https://download.pytorch.org/whl/cu130` | wheel index for bootstrap |

## Two GPUs in one chassis: the module power budget

A DGX Station shares one power budget across GPU, CPU and memory.  Adding a
second card makes the platform lower that budget: with a GB300 plus an RTX PRO
6000 the module reports **1250 W instead of 1600 W**, and the GB300 then holds
~1040 W under full load instead of ~1290 W — about 11 % less tensor throughput,
while HBM bandwidth and FP32 stay identical.  That is a platform power setting,
not a defect, and `bench.py` records it (`module_power_limit_w` vs
`module_power_default_w`) so the report can show the binding limit instead of
the sum of the GPU limits.

Two consequences for a burn-in:

- A per-GPU power gate (`--min-power-fraction 0.95`) is meaningless when the
  module budget caps the card: the GB300 sits at ~80 % of its own 1300 W limit
  because the rest of the budget goes to the other GPU.  Run without a gate and
  read the module row, or gate on the module.
- Measure each GPU in its own process (`bench.py` and `gpu_stress.py` already
  do).  A GB300 in ATS mode next to a card in HMM mode can make
  `cudaGetDeviceCount()` fail with `cudaErrorSystemNotReady` (802) when both are
  opened in one process.

## Driver upgrade

A kernel update can leave the GPU driver dead (the DKMS package is removed or
never rebuilt for the new kernel) and the installed branch is often several
releases behind what the archive offers.  `driver_upgrade.sh` picks the newest
`nvidia-driver-<branch>-open` metapackage, prefers the prebuilt
`linux-modules-nvidia-<branch>-open-<kernel>` package when the archive has one
(seconds instead of a ~15 min DKMS build), and verifies the result:

```bash
export SYS_STRESS_HOST=user@host
./driver_upgrade.sh                  # dry run: current driver, newest branch, apt plan
./driver_upgrade.sh --apply          # install it
./driver_upgrade.sh --branch 620 --apply
```

A loaded kernel module cannot be replaced in place while a display manager
holds `nvidia_drm`, so the script says whether a reboot is required instead of
pretending the upgrade is live.  Re-run `bootstrap_remote.sh` afterwards if the
venv did not survive, and re-measure — numbers from a different driver branch
are not comparable.

## PDF report

`report.py` turns a JSON result into a fixed-layout document (A4) that can be
sent to a customer: cover block, host table, cross-GPU summary, one page per
GPU with achieved-vs-datasheet bars, observations, methodology and sources.

```bash
python3 report.py results/bench-*.json -o report.pdf \
    --title "DGX Station — GPU Benchmark" \
    --subtitle "Leistungsmessung FLOPS, Speicherbandbreite und Interconnect" \
    --operator "primeLine Solutions GmbH"
```

Or let the runner do it:

```bash
export SYS_STRESS_REPORT_TITLE="DGX Station — GPU Benchmark"
export SYS_STRESS_REPORT_SUBTITLE="Kunde / Projekt"
export SYS_STRESS_REPORT_OPERATOR="primeLine Solutions GmbH"
./run_remote.sh --pdf all
```

Options: `--lang de|en` (default `de`), `--notes "…"` for a free-text
paragraph, `--html-only` to skip PDF conversion.  The HTML is always written
next to the PDF.

### Full-load proof page

`--stress <json>` adds a **Volllast-Nachweis** page: the burn-in numbers as
evidence, read straight from the JSON that `gpu_stress.py --json` writes.

```bash
python3 report.py results/bench-*.json -o report.pdf --stress stress.json
```

The page shows a PASSED/FAILED verdict, the configuration (backend, GEMM mix,
GEMM size, streams, power gate), sustained power per GPU with its share of the
limit, sustained TFLOP/s and HBM bandwidth with its share of the datasheet
peak, the node total and the acceptance criteria.  Repeatable — one page per
run, so a multi-node delivery gets one proof page per node.

### Function-check page

`--health <json>` adds a **Funktionsprüfung** page: the machine state as its
own page, read from the JSON that `health.py --json` writes.

```bash
python3 health.py --json health.json          # on the host (root for dmesg)
python3 report.py results/bench-*.json -o report.pdf --health health.json
```

`health.py` is stdlib-only and needs no root for the GPU part; run it as root
(or with `kernel.dmesg_restrict=0`) so the Xid check can read the kernel log.
It reports driver + kernel module, ECC mode and error counters, retired pages,
Xid errors, host-RAM EDAC counters, PCIe link, idle temperature, power limit
and module budget, RAM and storage.  A check that cannot be evaluated is
reported as `unknown` ("nicht geprüft") — never as passed.  Repeatable, one
page per snapshot.

### Re-issuing a report with a different date

The cover date is the measurement timestamp from the JSON.  `--date` overrides
it without touching the raw data — useful when a report is re-issued later:

```bash
python3 report.py results/bench-*.json -o report.pdf --date now
python3 report.py results/bench-*.json -o report.pdf --date 2026-11-30T12:08
```

`now` uses the current local time; anything else is parsed as an ISO timestamp.
The footer always shows the actual generation time, so the two stay
distinguishable.

```bash
export SYS_STRESS_STRESS_JSON=~/stress-hgx-b300.json   # picked up by --pdf
./run_remote.sh --pdf all
```

PDF conversion uses **WeasyPrint** (real page numbers via CSS paged media),
then **headless Chrome**, then **wkhtmltopdf** — whichever is installed.  No
Python dependencies beyond the standard library.

The report derives its findings from the data, not from a template: it states
the share of datasheet peak per metric, whether the card hit its power limit,
the sustained clock versus the maximum, and the peak temperature.  Missing
datasheet figures (NVIDIA publishes no dense FP8/BF16/TF32 numbers for the
RTX PRO 6000 Max-Q) are shown as "kein Dense-Wert" rather than guessed.

## Direct usage on the machine

```bash
python3 bench.py info                       # devices, topology, driver
python3 bench.py hbm                        # memory bandwidth only
python3 bench.py compute --dtype bf16 fp8   # selected precisions
python3 bench.py interconnect               # host <-> device
python3 bench.py p2p                        # device <-> device
python3 bench.py cpu                        # host CPU
python3 bench.py all --json report.json     # everything
```

Useful flags: `--gpu 0 1` (nvidia-smi indices), `--matrix 16384` (GEMM
dimension), `--hbm-gib 8` (buffer size per stream), `--iters 10` (timed
repetitions).

## One process per GPU (why)

On systems that mix GPU addressing modes — for example a Grace-Blackwell
`GB300` running in **ATS** mode next to a discrete `RTX PRO 6000` in **HMM**
mode — the two cards cannot share a CUDA context: `cudaGetDeviceCount()`
returns `cudaErrorSystemNotReady` (802) as soon as both are visible to one
process.  `bench.py` therefore runs every GPU in its own child process pinned
with `CUDA_VISIBLE_DEVICES=<uuid>`, and reports P2P as skipped when the pair
cannot be opened together.  The same quirk also means a plain
`torch.cuda.device_count()` may under-report the installed GPUs; the suite
enumerates via `nvidia-smi` instead.

## Datasheet references

Peaks used for the percentage column (dense, i.e. non-sparse):

* **Blackwell Ultra / HGX B300** — [NVIDIA Blackwell Ultra datasheet](https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-ultra-datasheet),
  "Individual Blackwell Ultra GPU Specifications", HGX B300 column
  (270 GB HBM3E, 7.7 TB/s): FP4 14 PFLOPS, FP8 4.5 PFLOPS, FP16/BF16
  2.25 PFLOPS, TF32 1.1 PFLOPS, FP32 75 TFLOPS, FP64 1.2 TFLOPS.
  The datasheet prints FP8/BF16/TF32 as sparse values with the note
  "dense is ½ sparse spec shown".
* **RTX PRO 6000 Blackwell Max-Q Workstation Edition** — [NVIDIA workstation datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/professional-desktop-gpus/rtx-pro-6000-max-q/workstation-datasheet-blackwell-rtx-pro-6000-max-q-nvidia-us-5349650-web.pdf):
  96 GB GDDR7, 1792 GB/s, 3511 AI TOPS FP4 *with sparsity* (→ 1755 dense),
  300 W.  NVIDIA publishes no dense FP8/BF16/TF32 figures for this SKU, so
  those rows are reported without a percentage.

## Two traps that make a healthy card look slow

**Power averaging over the ramp.** A GB300 needs about a second to go from
idle to its sustained clock. Averaging that ramp into a 3 s phase understates
power by 40 % or more — it made a card sitting at its 1300 W limit report
550 W. `PowerSampler.since()` therefore drops the first second of every phase
(`skip_seconds=1.0`) and samples at 0.25 s.

**Module power budget.** On Grace-Blackwell the GPU shares a power budget with
the CPU and memory. `nvidia-smi` reports the GPU limit (1300 W) *and* a module
limit; if the platform caps the module below its default (e.g. 1250 W instead
of 1600 W), the GPU stops at ~1125 W and looks 12 % slower than an identical
card in another chassis. The suite records `module_power_limit_w` /
`module_power_default_w` and the report calls it out. Same VBIOS, same board
part number, different platform setting.

## Reading the numbers

* **HBM copy/triad** should land at 75–90 % of the datasheet bandwidth with
  buffers of 8 GiB.  Much lower means ECC overhead, a throttled memory clock
  or a shared card.
* **BF16/FP8 GEMM** at 16384³ typically reaches 70–80 % of dense peak with
  cuBLAS.  FP4 with block scales is lower (50–60 %) because the scaling
  factors cost extra bandwidth.
* **FP32** is the CUDA-core peak and should be close to 100 % — it is the
  cleanest health check for clock throttling.
* **Power** shows whether the workload actually reached the limit.  A card at
  40 % of its power limit while reporting 40 % of peak FLOPS is power-capped,
  not broken.
* Phases run for `--seconds` (default 3 s) each, so the reported clocks are
  **sustained** clocks, not the boost clock a 5 ms burst would show.  On a
  power-limited card that alone explains a 30–50 % gap to the datasheet.

## Reference results

Measured on a DGX Station (driver 620.73.04, torch 2.14.1+cu130, 72-core
Neoverse-V2, 494 GiB RAM), `bench.py all` with defaults:

| Metric | RTX PRO 6000 Max-Q (300 W) | GB300 (1300 W) |
|--------|---------------------------:|---------------:|
| HBM read | 1,638 GB/s (91 %) | 6,123 GB/s (79 %) |
| HBM write | 1,636 GB/s (91 %) | 7,088 GB/s (92 %) |
| HBM copy | 1,463 GB/s (82 %) | 6,410 GB/s (83 %) |
| HBM triad | 1,517 GB/s (85 %) | 6,548 GB/s (85 %) |
| fp32 GEMM | 50.4 TFLOP/s | 72.6 TFLOP/s (97 %) |
| tf32 GEMM | 123.4 TFLOP/s | 871 TFLOP/s (79 %) |
| bf16 GEMM | 264.0 TFLOP/s | 1,716 TFLOP/s (76 %) |
| fp16 GEMM | 257.2 TFLOP/s | 1,617 TFLOP/s (72 %) |
| fp8 GEMM | 504.7 TFLOP/s | 3,230 TFLOP/s (72 %) |
| fp4 GEMM | 958.5 TFLOP/s (55 %) | 7,366 TFLOP/s (53 %) |
| H2D (pinned) | 55.1 GB/s (PCIe 5.0 x16) | 394.5 GB/s (NVLink-C2C) |
| D2H (pinned) | 57.2 GB/s | 380.4 GB/s |
| CPU triad | 203.7 GB/s (72 threads) | — |
| CPU GEMM | 2,424 GFLOP/s | — |

Both cards are power-limited under sustained tensor load: the GB300 settles at
~1.3–1.4 GHz (max 2.07 GHz) and ~1.1 kW of its 1.3 kW budget, the RTX at
~1.4 GHz (max 3.09 GHz) and its full 300 W.  That is why the tensor rows sit
below the boost-clock datasheet peaks while fp32 (which does not hit the power
limit) reaches 97 %.
