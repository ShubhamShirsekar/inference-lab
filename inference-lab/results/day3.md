# Day 3 Results: Quantization Ladder

> **Status:** Speed benchmarks archived pending clean `--load-mode none` rerun; 50-chunk WikiText-2 quality reference preserved.
>
> - **Archived `mmap`-polluted speed & quality report:** [`archive-mmap-baseline/day3-mmap-polluted.md`](./archive-mmap-baseline/day3-mmap-polluted.md)
> - **Audit & ecosystem gates:** [`../learnings/checkpoint-5.md`](../learnings/checkpoint-5.md), [`../learnings/checkpoint-6.md`](../learnings/checkpoint-6.md), and [`../docs/ecosystem-mapping.md`](../docs/ecosystem-mapping.md) (clean reruns will enforce the `/proc/vmstat` zero-paging gate and greedy CUDA-vs-CPU parity sanity check).

## Preserved Quality Reference (50-Chunk WikiText-2 vs. `Q4_K` Base)

| Quant | File Size (GiB) | Effective BPW | Mean PPL | Mean KL Divergence vs. Q4 | Top-1 Token Agreement | Fit Notes (`--load-mode none`, 6 GB VRAM + 10 GiB WSL2 RAM) |
|---|---:|---:|---:|---:|---:|---|
| `UD-Q2_K_XL` | 12.67 | 2.74 | 42.10 ± 1.54 | 0.9129 ± 0.0157 | 65.42% | **Primary fit** (~4.6 GiB VRAM + ~8.1 GiB RAM at `N=31–32`) |
| `UD-IQ3_XXS` | 13.58 | 2.93 | 64.45 ± 2.74 | 0.9781 ± 0.0193 | 66.64% | **Borderline fit** (~4.8 GiB VRAM + ~8.8 GiB RAM at `N=32–33`; to be tested) |
| `UD-Q3_K_XL` | 17.27 | 3.73 | 43.21 ± 1.61 | 0.5934 ± 0.0129 | 73.55% | Spills ~12+ GiB to CPU (exceeds 10 GiB WSL2 RAM) |
| `UD-Q4_K_XL` | 23.38 | 5.05 | 88.72 ± 4.28* | — (reference) | 100% | Spills ~18+ GiB to CPU (reference only) |

*\*Note: Standalone Q4 PPL reported `88.72`, whereas `Mean PPL(base)` during `--kl-divergence` runs reported `72.82`. Speed columns will be re-measured with `--load-mode none` and the zero-paging `/proc/vmstat` gate.*
