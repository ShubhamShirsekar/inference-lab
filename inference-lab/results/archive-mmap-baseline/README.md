# Archived Baseline: Pre-Audit Runs (`mmap` Page-Cache Thrashing Regime)

**Archived on:** 2026-12-25  
**Reason for archiving:** Full lab audit ([checkpoint-5.md](../../learnings/checkpoint-5.md)) proved that Days 3–5 speed benchmarks were heavily polluted by OS disk paging rather than measuring true GPU/CPU inference speed, and Day 2 contained unverified placeholder numbers.

## Why These Runs Were Polluted (The "Before" Baseline)

1. **`mmap` Double-Buffering Inside 10 GiB WSL2 RAM:** `llama-server` ran with default `mmap` file mapping (logging `W llama_model_loader: tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance`). Mapping the 12.67 GiB `Flint v1.1 Q2_K_XL` GGUF into WSL2's ~9.35 GiB usable page cache kept ~3.5–4.5 GiB of GPU-copied weights cached in Linux RAM alongside ~8.2–9.7 GiB of CPU MoE experts. Every request overflowed RAM and triggered cyclic SSD page faults (`51.44 GiB` read from disk across 8 requests in `../controlled-repeat-20261224-133335/vmstat.log`, while the RTX 4050 GPU sat in idle `P8` power state 89.8% of the time).
2. **Under-filled VRAM at `N_CPU_MOE=40`:** Because of initial page-cache luck on row 0 of `offload-1-mmap.csv`, `N=40` (`9.59 tok/s`) was selected even though it left ~2.47 GB of fast 6 GB VRAM unused (`3,689 / 6,140 MiB`) and stranded ~9.7 GiB on CPU. A controlled repeat of `(N=40, t=4)` collapsed to `0.89 tok/s` (`../controlled-repeat-20261224-133335/probe-512.csv`).
3. **Silent Windows WDDM Shared-Memory Spillover at `N <= 29`:** At `N=28` and `N=24`, VRAM capped at `~5,885 MiB` instead of throwing CUDA OOM because Windows WDDM silently spilled GPU allocations over PCIe into Windows RAM.

## Contents of This Archive

- [`day2-unverified.md`](./day2-unverified.md) — Original Day 2 memory-accounting draft (contained unverified placeholder estimates).
- [`day3-mmap-polluted.md`](./day3-mmap-polluted.md) — Original Day 3 quantization speed & 50-chunk WikiText-2 PPL/KLD report. *(Note: the 50-chunk perplexity and KL-divergence quality measurements remain useful reference data; the tok/s columns were polluted by disk paging.)*
- [`day4-mmap-polluted.md`](./day4-mmap-polluted.md) & [`offload-1-mmap.csv`](./offload-1-mmap.csv) — Original 20-cell MoE offload & thread sweep under `mmap` (also plotted in `../day4-offload-decode.png`).
- [`kvcache-mmap.csv`](./kvcache-mmap.csv) — Original 27-cell Day 5 KV-cache sweep (`0.59–1.36 tok/s`, `247–364 s` TTFT due to disk thrashing; VRAM MiB scaling column remains informative). Raw server logs are in `../server_logs/kvcache_*.log`.
- Diagnostic proof logs remain in `../controlled-repeat-20261224-133335/` (`vmstat.log`, `gpu.csv`, `probe-512.csv`, `probe-2048.csv`, `server_logs/`).

Use these numbers strictly as the **"Before (`mmap` thrashing)"** comparison against the clean `--load-mode none` runs.
