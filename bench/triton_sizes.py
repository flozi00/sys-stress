"""One-off probe 5: buffer size and concurrency effects on the tuned copy.

- tuned Triton copy at 4 / 8 / 16 GiB buffers
- two concurrent copies on separate streams (half each) vs one big copy
- the alternating src->dst / alt->src pattern exactly as the stress test does
"""
import sys
import torch
import triton
import triton.language as tl

PEAK_GBS = 4000.0


@triton.jit
def _copy_kernel(src_ptr, dst_ptr, BLOCK: tl.constexpr, UNROLL: tl.constexpr):
    pid = tl.program_id(axis=0).to(tl.int64)
    base = pid * BLOCK * UNROLL
    for i in tl.static_range(UNROLL):
        offsets = base + i * BLOCK + tl.arange(0, BLOCK)
        tl.store(dst_ptr + offsets, tl.load(src_ptr + offsets))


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
    torch.cuda.set_device(index)
    free, _total = torch.cuda.mem_get_info(index)
    cap = int(min(24 * 1024**3, free * 0.18))
    print(f"GPU{index} (buffer sizes capped at {cap / 2**30:.0f} GiB)")

    for gib in (2, 4, 8, 16):
        size = int(min(gib * 1024**3, cap))
        n = size // 4
        src = torch.randn(n, device="cuda", dtype=torch.float32)
        src2 = torch.randn(n, device="cuda", dtype=torch.float32)
        dst = torch.empty_like(src)
        # single copy, one kernel, a few configs
        best = ("", 0.0)
        for b, w, u in ((256, 2, 2), (1024, 4, 1), (512, 2, 1), (1024, 8, 1)):
            try:
                t = timed(lambda: _copy_kernel[(n // (b * u),)](src, dst, BLOCK=b, UNROLL=u, num_warps=w))
            except Exception:
                continue
            gbs = 2 * size / t / 1e9
            if gbs > best[1]:
                best = (f"B{b} w{w} u{u}", gbs)
        # alternating two-buffer pattern, as the stress test does it
        t = timed(lambda: (dst.copy_(src), src.copy_(src2)), iters=3)
        alt_torch = 4 * size / t / 1e9
        t = timed(lambda: (_copy_kernel[(n // 512,)](src, dst, BLOCK=512, UNROLL=1, num_warps=2),
                           _copy_kernel[(n // 512,)](src2, src, BLOCK=512, UNROLL=1, num_warps=2)), iters=3)
        alt_triton = 4 * size / t / 1e9
        # two half-size copies on two streams, concurrent
        half = n // 2
        s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
        def two_streams():
            with torch.cuda.stream(s1):
                _copy_kernel[(half // 512,)](src, dst, BLOCK=512, UNROLL=1, num_warps=2)
            with torch.cuda.stream(s2):
                _copy_kernel[(half // 512,)](src[half:], dst[half:], BLOCK=512, UNROLL=1, num_warps=2)
        t = timed(two_streams, iters=3)
        concurrent = 4 * size / t / 1e9
        print(f"  {gib:2d} GiB: best single={best[1]:7.1f} [{best[0]}]  "
              f"alt-torch={alt_torch:7.1f}  alt-triton={alt_triton:7.1f}  "
              f"2-streams={concurrent:7.1f}  "
              f"({100 * best[1] / PEAK_GBS:.1f}% peak)", flush=True)
        del src, src2, dst
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
