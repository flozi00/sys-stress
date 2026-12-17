"""One-off probe 3: fine sweep of Triton streaming kernels on one GPU.

read / copy / triad (2R+1W) / quad (3R+1W) with BLOCK and num_warps sweep,
looking for the highest sustainable bus traffic in GB/s (percent of the
datasheet peak is printed for reference).
"""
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
def _triad_kernel(a_ptr, b_ptr, c_ptr, scalar, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0).to(tl.int64)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(a_ptr + offsets)
    b = tl.load(b_ptr + offsets)
    tl.store(c_ptr + offsets, a + scalar * b)


@triton.jit
def _quad_kernel(a_ptr, b_ptr, c_ptr, d_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0).to(tl.int64)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(a_ptr + offsets)
    b = tl.load(b_ptr + offsets)
    c = tl.load(c_ptr + offsets)
    tl.store(d_ptr + offsets, a + b + c)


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


def main():
    index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    gib = float(sys.argv[2]) if len(sys.argv) > 2 else 16.0
    torch.cuda.set_device(index)
    free, _total = torch.cuda.mem_get_info(index)
    size = int(min(gib * 1024**3, free * 0.18))
    n = size // 4
    src = torch.randn(n, device="cuda", dtype=torch.float32)
    src2 = torch.randn(n, device="cuda", dtype=torch.float32)
    src3 = torch.randn(n, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    partial = torch.empty(1 << 24, device="cuda", dtype=torch.float32)
    best = {}

    def note(name, gbs, cfg):
        if gbs > best.get(name, (0.0, None))[0]:
            best[name] = (gbs, cfg)
        print(f"  {name:6s} {cfg}: {gbs:7.1f} GB/s  ({100 * gbs / PEAK_GBS:4.1f}%)", flush=True)

    print(f"GPU{index} buffer {size / 2**30:.1f} GiB, n={n}")
    for block in (256, 512, 1024, 2048):
        for warps in (1, 2, 4, 8):
            for unroll in (1, 2, 4):
                grid = (n // (block * unroll),)
                if grid[0] < 1 or grid[0] > (1 << 24):
                    continue
                t = timed(lambda: _read_kernel[grid](src, partial, BLOCK=block, UNROLL=unroll, num_warps=warps))
                note("read", size / t / 1e9, f"B{block} w{warps} u{unroll}")
                t = timed(lambda: _copy_kernel[grid](src, dst, BLOCK=block, UNROLL=unroll, num_warps=warps))
                note("copy", 2 * size / t / 1e9, f"B{block} w{warps} u{unroll}")
            grid = (n // block,)
            t = timed(lambda: _triad_kernel[grid](src, src2, dst, 2.0, BLOCK=block, num_warps=warps))
            note("triad", 3 * size / t / 1e9, f"B{block} w{warps}")
            t = timed(lambda: _quad_kernel[grid](src, src2, src3, dst, BLOCK=block, num_warps=warps))
            note("quad", 4 * size / t / 1e9, f"B{block} w{warps}")

    print("\nBEST:")
    for name, (gbs, cfg) in best.items():
        print(f"  {name:6s} {gbs:7.1f} GB/s ({100 * gbs / PEAK_GBS:4.1f}%)  [{cfg}]")


if __name__ == "__main__":
    main()
