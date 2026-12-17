"""One-off probe 4: focused sweep around the winning configs + MCLK check.

Wrap every launch in try/except (some BLOCK/warps combos are rejected by the
AMD backend with 'invalid argument').  While the copy loop runs, sample the
hwmon mem clock to verify HBM actually reaches its maximum under load.
"""
import os
import sys
import torch
import triton
import triton.language as tl

PEAK_GBS = 4000.0


@triton.jit
def _read_kernel(src_ptr, out_ptr, BLOCK: tl.constexpr, UNROLL: tl.constexpr):
    pid = tl.program_id(axis=0).to(tl.int64)
    base = pid * BLOCK * UNROLL
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in tl.static_range(UNROLL):
        acc += tl.load(src_ptr + base + i * BLOCK + tl.arange(0, BLOCK))
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


@triton.jit
def _copy_kernel(src_ptr, dst_ptr, BLOCK: tl.constexpr, UNROLL: tl.constexpr):
    pid = tl.program_id(axis=0).to(tl.int64)
    base = pid * BLOCK * UNROLL
    for i in tl.static_range(UNROLL):
        offsets = base + i * BLOCK + tl.arange(0, BLOCK)
        tl.store(dst_ptr + offsets, tl.load(src_ptr + offsets))


@triton.jit
def _fill_kernel(dst_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0).to(tl.int64)
    tl.store(dst_ptr + pid * BLOCK + tl.arange(0, BLOCK), 1.0)


def timed(fn, iters=4, warmup=2):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters / 1000.0


def mclk_mhz():
    """Current memory clock from the first GPU's hwmon (freq2_input)."""
    base = "/sys/class/kfd/kfd/topology/nodes"
    try:
        for node in sorted(os.listdir(base)):
            props = open(os.path.join(base, node, "properties")).read()
            if "simd_count 0" in props:
                continue
            minor = [l.split()[1] for l in props.splitlines() if l.startswith("drm_render_minor")][0]
            hw = f"/sys/class/drm/renderD{minor}/device/hwmon"
            d = os.path.join(hw, sorted(os.listdir(hw))[0])
            return int(open(os.path.join(d, "freq2_input")).read()) // 1000000
    except Exception:
        return -1
    return -1


def main():
    index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    gib = float(sys.argv[2]) if len(sys.argv) > 2 else 16.0
    torch.cuda.set_device(index)
    free, _total = torch.cuda.mem_get_info(index)
    size = int(min(gib * 1024**3, free * 0.18))
    n = size // 4
    src = torch.randn(n, device="cuda", dtype=torch.float32)
    src2 = torch.randn(n, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    partial = torch.empty(1 << 24, device="cuda", dtype=torch.float32)
    best = {}

    def note(name, gbs, cfg):
        if gbs > best.get(name, (0.0, ""))[0]:
            best[name] = (gbs, cfg)
        print(f"  {name:6s} {cfg}: {gbs:7.1f} GB/s  ({100 * gbs / PEAK_GBS:4.1f}%)", flush=True)

    print(f"GPU{index} buffer {size / 2**30:.1f} GiB, n={n}, mclk_start={mclk_mhz()} MHz")
    cases = [
        ("read", lambda b, w, u: _read_kernel[(n // (b * u),)](src, partial, BLOCK=b, UNROLL=u, num_warps=w), size),
        ("copy", lambda b, w, u: _copy_kernel[(n // (b * u),)](src, dst, BLOCK=b, UNROLL=u, num_warps=w), 2 * size),
        ("fill", lambda b, w, u: _fill_kernel[(n // b,)](dst, BLOCK=b, num_warps=w), size),
    ]
    for name, launch, moved in cases:
        blocks = (256, 512, 1024, 2048) if name != "fill" else (256, 1024, 4096)
        warps_l = (1, 2, 4, 8)
        for b in blocks:
            for w in warps_l:
                for u in ((1, 2, 4) if name != "fill" else (1,)):
                    try:
                        t = timed(lambda: launch(b, w, u))
                    except Exception as exc:
                        print(f"  {name:6s} B{b} w{w} u{u}: LAUNCH FAILED ({type(exc).__name__})", flush=True)
                        continue
                    note(name, moved / t / 1e9, f"B{b} w{w} u{u}")

    print("\nBEST:")
    for name, (gbs, cfg) in best.items():
        print(f"  {name:6s} {gbs:7.1f} GB/s ({100 * gbs / PEAK_GBS:4.1f}%)  [{cfg}]")

    # MCLK under sustained copy load
    print(f"\nmclk under load: {mclk_mhz()} MHz (sampled during copy loop)")
    import threading
    stop = threading.Event()
    seen = []
    def sampler():
        while not stop.is_set():
            seen.append(mclk_mhz())
            torch.cuda.synchronize if False else None
            import time as _t; _t.sleep(0.05)
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    grid = (n // (1024 * 2),)
    for _ in range(200):
        _copy_kernel[grid](src, dst, BLOCK=1024, UNROLL=2, num_warps=2)
    torch.cuda.synchronize()
    stop.set()
    th.join()
    print(f"mclk samples: min={min(seen)} max={max(seen)} (n={len(seen)})")


if __name__ == "__main__":
    main()
