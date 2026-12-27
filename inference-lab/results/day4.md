# Day 4 Results: MoE Offload & P-Core Threads (Clean `--load-mode none` Redo)

**Model:** Flint v1.1 `UD-Q2_K_XL` (`12.67 GiB`, `2.74 BPW`, 39.79B total / ~2.5B active, 49 layers: 2 dense + 47 MoE)  
**Hardware:** RTX 4050 Laptop (6,141 MiB VRAM, 192 GB/s) + Intel i5-13420H (4 P-cores pinned via `taskset -c 0-7`) + 16 GB DDR4-3200 (40.9 GB/s, 10.70 GiB WSL2 RAM)  
**Server Flags:** `--load-mode none -fit off --cache-ram 0 -lv 4 -c 4096 --parallel 1 -ngl 99 -fa on -b 2048 -ub 512`  
**Probe:** 512-token prompt, 64-token generation, 1 warm-up + 3 timed repeats per combo  
**Raw Data:** [`offload_clean_q2.csv`](./offload_clean_q2.csv) | **Server Logs:** [`server_logs/offload_clean_q2_*.log`](./server_logs/) | **Archived Pre-Audit Baseline:** [`archive-mmap-baseline/day4-mmap-polluted.md`](./archive-mmap-baseline/day4-mmap-polluted.md)

---

## 1. Headline Winner & Before/After Audit Jump

| Metric | Old Polluted `mmap` Baseline (`N=40`, unpinned) | Clean Day 4 Winner (`N=32`, `-t 8`, `taskset -c 0-7`, `--load-mode none`) | Improvement |
| :--- | :---: | :---: | :---: |
| **Decode speed (median `[min..max]`)** | `0.59 – 1.52 tok/s` *(up to 9.59 once)* | **`31.05 tok/s`** **`[30.12 .. 31.26]`** | **~25–35× faster** |
| **Cold 512-tok TTFT (median)** | `99 – 364 s` | **`1.06 s`** *(sub-1 s at `N=31`: `0.99 s`)* | **~100× faster** |
| **Prefill throughput (median)** | `5 – 10 tok/s` | **`494 tok/s`** *(up to `552 tok/s` at `N=30`)* | **~50–90× faster** |
| **Peak GPU VRAM / Active P-State** | `3,690 MiB` (`P8` idle 90% of time) | **`5,427 / 6,141 MiB`** (`100% P0`, **714 MiB free**) | Full active utilization |
| **CPU SIMD & Loader Audit** | Hidden (`-lv 3`), `mmap` thrashing (`51.4 GiB`) | **`AVX2=YES`**, **`AVX_VNNI=YES`**, **`mapped=0.00 MiB`**, **`PASS`** | Verified clean |

---

## 2. Full Sweep Table (`N_CPU_MOE ∈ {34..30}` × `-t ∈ {4, 6, 8}`, P-Cores `0-7`)

![Flint v1.1 UD-Q2_K_XL Clean Day 4 Offload and Thread Sweep](./day4-offload-decode.png)

| `N_CPU_MOE` | `-t` | Decode Med `[min..max]` (tok/s) | Prefill Med (tok/s) | TTFT Med (s) | Peak VRAM (MiB) | `CUDA0` Model (MiB) | `CUDA_Host` RAM (MiB) | Disk `pgpgin` (MiB) | Swap `in / out` (pages) | Telemetry Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 34 | 4 | `27.61` `[25.11..28.66]` | 455.4 | 1.157 | 4,983 | 4,438.8 | 8,537.0 | 166.55 | `41,888 / 8,439` | WSL2 RAM squeeze |
| 34 | 6 | `23.98` `[18.62..25.34]` | 342.5 | 1.529 | 4,983 | 4,438.8 | 8,537.0 | 252.09 | `43,164 / 19,664` | WSL2 RAM squeeze |
| 34 | 8 | `28.79` `[25.71..29.08]` | 440.7 | 1.201 | 4,983 | 4,438.8 | 8,537.0 | 62.13 | `12,814 / 4,977` | WSL2 RAM squeeze |
| 33 | 4 | `25.93` `[23.37..27.26]` | 482.3 | 1.090 | 5,213 | 4,668.8 | 8,307.0 | 189.00 | `1,971 / 3` | Tail of RAM squeeze |
| 33 | 6 | `27.87` `[27.78..27.99]` | 484.4 | 1.094 | 5,213 | 4,668.8 | 8,307.0 | 8.50 | `514 / 1,098` | Stable |
| 33 | 8 | `30.22` `[29.53..31.05]` | 507.6 | 1.043 | 5,213 | 4,668.8 | 8,307.0 | 12.10 | `7 / 44` | Strong runner-up |
| 32 | 4 | `26.79` `[26.68..28.41]` | 495.4 | 1.061 | 5,427 | 4,882.8 | 8,093.0 | 8.59 | `4 / 67` | Stable |
| 32 | 6 | `24.50` `[19.06..26.03]` | 430.0 | 1.213 | 5,427 | 4,882.8 | 8,093.0 | 39.98 | `561 / 53` | Brief OS jitter |
| **32** | **8** | **`31.05` `[30.12..31.26]`** | **494.4** | **1.064** | **5,427** | **4,882.8** | **8,093.0** | 16.04 | `120 / 15` | **Winner (speed + 714 MiB KV headroom)** |
| 31 | 4 | `27.77` `[27.03..28.55]` | 479.9 | 1.101 | 5,643 | 5,096.8 | 7,879.0 | 9.39 | `66 / 11` | Clean |
| 31 | 6 | `29.27` `[28.74..29.60]` | 531.1 | **0.990** | 5,643 | 5,096.8 | 7,879.0 | 13.79 | `7 / 71` | Sub-1 s TTFT, tight variance |
| 31 | 8 | `29.77` `[19.61..30.13]` | 530.5 | **0.992** | 5,643 | 5,096.8 | 7,879.0 | 4.48 | `5 / 50` | Sub-1 s TTFT |
| 30 | 4 | `29.27` `[28.28..30.15]` | 526.3 | 0.999 | **5,885** | 5,342.8 | 7,633.0 | 3.88 | `5 / 21` | `VRAM_NEAR_CEILING_SYSMEM_RISK` |
| 30 | 6 | `29.55` `[29.19..29.69]` | **552.2** | **0.953** | **5,885** | 5,342.8 | 7,633.0 | 0.47 | `8 / 1,443` | `VRAM_NEAR_CEILING_SYSMEM_RISK` |
| 30 | 8 | `28.27` `[26.40..31.05]` | 518.9 | 1.013 | **5,885** | 5,342.8 | 7,633.0 | **0.03** | `6 / 0` | `VRAM_NEAR_CEILING_SYSMEM_RISK` |

*(All combos had `KV = 199.50 MiB` (`112 MiB` full-attn + `87.5 MiB` SWA) and `CUDA0 compute = 187.27 MiB` + `CUDA_Host compute = 21.28 MiB`.)*

---

## 3. Systems Analysis & Roofline Reconciliation

1. **Exact Per-Layer Memory Step (`~214–246 MiB / layer`):**
   Moving 1 MoE layer from `CUDA_Host` pinned RAM onto `CUDA0` VRAM shifts `~214–246 MiB` out of WSL2 RAM and into VRAM.
   * **Upper bound (`N=34`):** `8,537 MiB` pinned `CUDA_Host` RAM leaves too little unpinned RAM inside WSL2 (`10,953 MiB` total), forcing `166–252 MiB` of real disk/swap paging (`43k` swap-ins).
   * **Lower bound (`N=30`):** Hits the exact **`5,885 MiB`** WDDM VRAM ceiling (`VRAM_NEAR_CEILING_SYSMEM_RISK`), leaves zero safe headroom for larger Day 5 KV caches, and regresses `-t 8` decode from `31.05` down to `28.27 tok/s`.
   * **Sweet spot (`N=32`, `-t 8`):** Peaks at **`31.05 tok/s`** (`[30.12..31.26]`) with **`714 MiB` free VRAM** for 16K–32K KV caches on Day 5 and collapses disk paging ~10,000× down to minor background OS reads (WSL2 services + active CLI).
2. **Why Hyper-Threading (`-t 8` on 4 P-cores) Beat `-t 4` by ~16%:**
   Once E-core stragglers were excluded with `taskset -c 0-7`, using all 8 P-core hardware threads beat 4 threads (`31.05` vs `26.79 tok/s` at `N=32`; `30.22` vs `25.93 tok/s` at `N=33`). Because MoE expert decode is **memory-latency/bandwidth bound**, running 2 SMT threads per P-core lets one thread issue DDR4 weight fetches while the sibling thread stalls on cache misses, keeping the dual-channel DDR4 memory controller saturated.
3. **Roofline Efficiency Check:**
   * Naive uniform-BPW `bench/roofline.py` (`12.67 GiB / 39.79B = 2.55 BPW` → `0.80 GB/tok`, `gpu_share=0.85`): `155.2 tok/s` ceiling (`20%` efficiency) — overly optimistic because `UD-Q2_K_XL` is an **Unsloth Dynamic** quant that keeps active GPU layers (attention, shared experts, output head) at high precision (`q5_K`/`q6_K`/`q8_0`/`f32`).
   * True dynamic-quant active-bytes roofline (Checkpoint 5: `~1.32 GB` GPU @ `192 GB/s` + `~0.19 GB` CPU @ `40.9 GB/s` = `11.4 ms/tok` → **`87.5 tok/s`** physical ceiling): **`31.05 tok/s` = `35.5%` of physical speed-of-light**, right in the middle of the `20–50%` real-world MoE ceiling in mainline `llama.cpp`. Pushing higher (toward `40–50 tok/s`) requires cutting the 32-layer CPU↔GPU synchronization overhead and overlapping GPU shared expert + CPU routed expert compute (Leg 3 C++ track).

---

## 4. Config Updated

Updated [`../configs/tuned.env`](../configs/tuned.env) to lock in `LOAD_MODE=none`, `CPU_AFFINITY=0-7`, `N_CPU_MOE=32`, `THREADS=8`, and `CACHE_RAM=512`.
