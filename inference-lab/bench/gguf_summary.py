#!/usr/bin/env python3
"""Where do the bytes live? Buckets a GGUF's tensors so you can decide what belongs in VRAM.
usage: python bench/gguf_summary.py path/to/first-part.gguf   (reads one file; multi-part = run per part)"""
import re
import sys
from collections import defaultdict

from gguf import GGUFReader

r = GGUFReader(sys.argv[1])
print("== metadata (selected) ==")
for k, f in r.fields.items():
    if re.search(r"architecture$|block_count|expert|context_length|head_count|sliding|embedding_length", k):
        try:
            print(f"{k} = {f.contents()}")
        except Exception:  # noqa: BLE001  (older gguf versions)
            print(f"{k} = {f.parts[f.data[0]]}")

def bucket(n):
    if "exps" in n: return "routed experts"
    if "shexp" in n or "shared" in n: return "shared expert"
    if "token_embd" in n: return "token embeddings (lookup, not read densely)"
    if n.startswith("output"): return "output head"
    if "attn" in n: return "attention"
    return "other (norms, router, dense ffn)"

tot = defaultdict(lambda: [0, 0])
pat = defaultdict(int)
for t in r.tensors:
    b = bucket(t.name)
    tot[b][0] += int(t.n_bytes); tot[b][1] += int(t.n_elements)
    pat[re.sub(r"\d+", "N", t.name)] += int(t.n_bytes)

total = sum(v[0] for v in tot.values())
print(f"\n== bytes by bucket (file total {total / 2**30:.2f} GiB) ==")
for k, (b, e) in sorted(tot.items(), key=lambda kv: -kv[1][0]):
    print(f"{k:48s} {b / 2**30:8.2f} GiB  {100 * b / total:5.1f}%  {e / 1e9:6.2f} B params")
print("\n== top tensor name patterns (check the bucketing matches this architecture) ==")
for p, b in sorted(pat.items(), key=lambda kv: -kv[1])[:15]:
    print(f"{b / 2**30:8.2f} GiB  {p}")
