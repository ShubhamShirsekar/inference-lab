#!/usr/bin/env python3
"""KV-cache size calculator. Defaults = Flint v1.1 model card: 49 layers (14 full attention,
35 sliding-window of 513), 4 KV heads, head_dim 128.
Compare the prediction with the 'KV buffer size' lines in llama-server's startup log."""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--layers", type=int, default=49)
ap.add_argument("--full-layers", type=int, default=14)
ap.add_argument("--kv-heads", type=int, default=4)
ap.add_argument("--head-dim", type=int, default=128)
ap.add_argument("--window", type=int, default=513)
ap.add_argument("--slots", type=int, default=1)
ap.add_argument("--ctx", default="4096,16384,65536,262144", help="comma list of context lengths PER SLOT")
a = ap.parse_args()

BYTES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}   # bytes per element
swa_layers = a.layers - a.full_layers
print(f"{'ctx/slot':>9} {'cache':>5} {'no-SWA (GB)':>12} {'SWA-aware (GB)':>15}")
for ctx in [int(x) for x in a.ctx.split(",")]:
    for name, b in BYTES.items():
        per_tok_layer = 2 * a.kv_heads * a.head_dim * b          # K and V
        naive = a.layers * per_tok_layer * ctx * a.slots
        swa = (a.full_layers * ctx + swa_layers * min(ctx, a.window)) * per_tok_layer * a.slots
        print(f"{ctx:9d} {name:>5} {naive / 2**30:12.3f} {swa / 2**30:15.3f}")
