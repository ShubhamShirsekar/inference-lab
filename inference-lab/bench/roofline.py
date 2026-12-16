#!/usr/bin/env python3
"""Back-of-envelope decode ceiling for a (possibly MoE, possibly offloaded) model.

Decode is memory-bound: each generated token must read all *active* weights once.
  time/token = gpu_bytes/gpu_bw + cpu_bytes/ram_bw     (experts computed on CPU, so no PCIe hop)
"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--file-gb", type=float, required=True, help="GGUF size on disk")
ap.add_argument("--total-params-b", type=float, required=True)
ap.add_argument("--active-params-b", type=float, required=True)
ap.add_argument("--gpu-bw", type=float, default=192.0, help="GB/s; RTX 4050 laptop spec ~192")
ap.add_argument("--ram-bw", type=float, required=True, help="GB/s; measure with membw.py")
ap.add_argument("--gpu-share", type=float, default=None,
                help="fraction of ACTIVE bytes read from VRAM (get it from gguf_summary.py); omit to see a table")
ap.add_argument("--measured", type=float, default=None, help="measured decode tok/s, to print efficiency")
a = ap.parse_args()

bpw = a.file_gb * 8 / a.total_params_b
active_gb = a.active_params_b * bpw / 8
print(f"avg bits/weight ~ {bpw:.2f}   active bytes per token ~ {active_gb:.2f} GB")


def tps(share):
    return 1 / (active_gb * share / a.gpu_bw + active_gb * (1 - share) / a.ram_bw)


shares = [a.gpu_share] if a.gpu_share is not None else [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
for s in shares:
    line = f"  gpu_share={s:4.2f}  ceiling ~ {tps(s):6.1f} tok/s"
    if a.measured and a.gpu_share is not None:
        line += f"   measured {a.measured:.1f} = {100 * a.measured / tps(s):.0f}% of ceiling"
    print(line)
