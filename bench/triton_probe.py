"""One-off probe 2: tuned Triton streaming kernels vs the torch defaults.

Sweeps BLOCK size and num_warps for read / copy / triad kernels that access
memory with full-width vectorized, unmasked, exact-divisible blocks, to find
the highest sustainable HBM bandwidth on the installed GPU.
"""
import itertools
import sys
import torch
import triton
import triton.language as tl


@triton.jit
def _read_kernel(src_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0).to(tl.int64)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src_ptr + offsets)
    s = tl.sum(x, axis=0)
    tl.store(out_ptr + pid, s)


@triton.jit
def _copy_kernel(src_ptr, dst_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0).to(tl.int64)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst_ptr + offsets, tl.load(src_ptr + offsets))


@triton.jit
def _triad_kernel(a_ptr, b_ptr, c_ptr, n_elements, scalar, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0).to(tl.int64)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(a_ptr + offsets)
    b = tl.load(b_ptr + offsets)
    tl.store(c_ptr + offsets, a + scalar * b)


def timed(fn, iters=5, warmup=2):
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
    size = int(min(gib * 1024**3, free * 0.20))
    n = size // 4
    src = torch.randn(n, device="cuda", dtype=torch.float32)
    src2 = torch.randn(n, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    partial = torch.empty(1 << 22, device="cuda", dtype=torch.float32)
    best = {"read": 0.0, "copy": 0.0, "triad": 0.0}

    print(f"GPU{index} buffer {size / 2**30:.1f} GiB, n={n}")
    for block, warps in itertools.product((1024, 2048, 4096, 8192, 16384), (4, 8, 16)):
        grid = (n // block,)
        t = timed(lambda: _read_kernel[grid](src, partial, n, BLOCK=block, num_warps=warps))
        gbs = size / t / 1e9
        best["read"] = max(best["read"], gbs)
        t = timed(lambda: _copy_kernel[grid](src, dst, n, BLOCK=block, num_warps=warps))
        gbs_c = 2 * size / t / 1e9
        best["copy"] = max(best["copy"], gbs_c)
        t = timed(lambda: _triad_kernel[grid](src, src2, dst, n, 2.0, BLOCK=block, num_warps=warps))
        gbs_t = 3 * size / t / 1e9
        best["triad"] = max(best["triad"], gbs_t)
        if max(gbs, gbs_c, gbs_t) > 3000:
            print(f"  BLOCK={block:5d} warps={warps:2d}  read={gbs:7.1f}  copy={gbs_c:7.1f}  triad={gbs_t:7.1f}", flush=True)

    print("BEST: " + "  ".join(f"{k}={v:.1f} GB/s ({100 * v / 4000:.1f}% of 4000)" for k, v in best.items()))


if __name__ == "__main__":
    main()
