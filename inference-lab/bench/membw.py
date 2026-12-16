#!/usr/bin/env python3
"""Rough sustained RAM read bandwidth (GB/s) using N threads. This is your CPU-side token-speed ceiling."""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--gb", type=float, default=2.0, help="array size, must exceed CPU caches")
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--threads", default="1,2,4,6,8,12")
args = ap.parse_args()

a = np.ones(int(args.gb * 2**30 / 8), dtype=np.float64)
for nt in [int(x) for x in args.threads.split(",")]:
    chunks = np.array_split(a, nt)
    best = 0.0
    with ThreadPoolExecutor(nt) as ex:
        for _ in range(args.reps):
            t = time.perf_counter()
            list(ex.map(np.sum, chunks))  # numpy reductions release the GIL
            best = max(best, a.nbytes / (time.perf_counter() - t) / 1e9)
    print(f"threads={nt:2d}  read bandwidth ~ {best:6.1f} GB/s")
print("Use the plateau value as --ram-bw in roofline.py (it is a floor; llama.cpp kernels may do slightly better).")
