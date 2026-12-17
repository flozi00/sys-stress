"""One-off probe: which access pattern reaches the highest HBM bandwidth?

Runs read / write / copy / triad on one GPU with several buffer sizes and
prints the best GB/s per case.  Used to pick the stress test's memory phase.
"""
import sys
import torch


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
    return start.elapsed_time(end) / iters / 1000.0  # seconds


def bench(index, size_gib):
    torch.cuda.set_device(index)
    free, _total = torch.cuda.mem_get_info(index)
    size = int(min(size_gib * 1024**3, free * 0.20))
    n = size // 4
    src = torch.randn(n, device="cuda", dtype=torch.float32)
    src2 = torch.randn(n, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    cases = [
        ("read ", lambda: torch.sum(src), 1 * size),
        ("write", lambda: dst.fill_(1.0), 1 * size),
        ("copy ", lambda: dst.copy_(src), 2 * size),
        ("triad", lambda: torch.add(src, src2, out=dst), 3 * size),
        ("triad_fma", lambda: torch.addcmul(dst, src, src2, value=1.0), 3 * size),
    ]
    out = []
    for name, fn, moved in cases:
        secs = timed(fn)
        out.append(f"{name}={moved / secs / 1e9:7.1f}")
    print(f"GPU{index} {size_gib:>3}GiB (real {size / 2**30:5.1f}GiB): " + "  ".join(out), flush=True)
    del src, src2, dst
    torch.cuda.empty_cache()


if __name__ == "__main__":
    index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    sizes = [float(x) for x in (sys.argv[2:] or ["4", "8", "16", "24"])]
    print(f"torch={torch.__version__} hip={torch.version.hip} gpus={torch.cuda.device_count()}")
    for gb in sizes:
        bench(index, gb)
