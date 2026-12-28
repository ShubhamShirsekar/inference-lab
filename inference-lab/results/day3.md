# Day 3 Results: Quantization Ladder (Clean `--load-mode none` Speed + 50-Chunk Quality)

**Model:** Flint v1.1 (`39.79B` total / `~2.5B` active MoE, `llama.cpp` build `756aea708`)  
**Hardware:** RTX 4050 Laptop (`6,141 MiB` VRAM) + Intel i5-13420H (P-cores pinned via `taskset -c 0-7`, `-t 8`) + `10.70 GiB` WSL2 DDR4-3200 (`4.00 GiB` swap)  
**Fixed Ladder Flags ([`bench/grids/quant_ladder.json`](../bench/grids/quant_ladder.json)):** `--load-mode none -fit off --cache-ram 0 -lv 4 -c 4096 --parallel 1 -ngl 99 --n-cpu-moe 34 -t 8 -fa on -b 2048 -ub 512` (`512`-tok prompt, `64`-tok decode, 1 warm-up + 3 timed repeats)  
**Raw Data:** [`quant_ladder_clean.csv`](./quant_ladder_clean.csv), [`iq3_fit_check.csv`](./iq3_fit_check.csv), [`offload_clean_q2.csv`](./offload_clean_q2.csv) | **Archived `mmap`-Polluted Baseline:** [`archive-mmap-baseline/day3-mmap-polluted.md`](./archive-mmap-baseline/day3-mmap-polluted.md)

---

## 1. Consolidated Clean Speed & Quality Table

| Quant | File Size (GiB) | Effective BPW | Pre-Launch Fit Gate (`1.0G` RAM / `0.25G` VRAM Reserve) | Fixed `N=34` `pp512` Med (tok/s) | Fixed `N=34` `tg64` Med `[min..max]` (tok/s) | Peak VRAM / `CUDA_Host` RAM (MiB) | Disk `pgpgin` (MiB) / Swap-In Pages | Mean PPL (WikiText-2, 50 chunks) | Mean KLD vs. `Q4_K` | Top-1 Agreement |
| :--- | ---: | ---: | :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: |
| **`UD-Q2_K_XL`** *(Serving Winner)* | **12.67** | **2.74** | **`PASS` (`FIT_OK`)** *(+1.57 GiB)* | **418.11** *(494.4 at `N=32`)* | **`31.14` `[23.99..31.55]`** *(`31.05` `[30.12..31.26]` at `N=32`)* | `4,983` / `8,537.0` *(`5,427` / `8,093.0` at `N=32`)* | `7.66 MiB` / `1,148` *(tail squeeze at `N=34`; resolved at `N=32`)* | **`42.10 ± 1.54`** | **`0.9129 ± 0.0157`** | `65.42%` |
| `UD-IQ3_XXS` | 13.58 | 2.93 | **`WARN` (`TIGHT_FIT_PAGING_RISK`)** | 440.61 | `26.94` `[23.66..27.44]` | `5,787` / `8,624.6` | `424.70 MiB` / `87,224` (`CONTAMINATED_PAGING`) | `64.45 ± 2.74` | `0.9781 ± 0.0193` | `66.64%` |
| `UD-Q3_K_XL` | 17.27 | 3.73 | **`FAIL` (`PREFLIGHT_OOM_BLOCKED`)** *(-3.03 GiB)* | 40.20 | `6.21` `[5.94..6.25]` | `5,869` (`CUDA0=6,240`) / `11,439.6` | `2,220.72 MiB` / `418,917` (heavy swap + WDDM spill) | `43.21 ± 1.61` | **`0.5934 ± 0.0129`** | **`73.55%`** |
| `UD-Q4_K_XL` *(Reference)* | 23.38 | 5.05 | **`FAIL` (`HARD_VM_OOM_BLOCKED`)** *(-9.14 GiB)* | OOM *(3.66 w/ `mmap`)* | OOM *(0.04 w/ `mmap`)* | `CUDA0=8,679.7` / `CUDA_Host=15,257.6` | Exceeded `14.7 GiB` WSL2 RAM+Swap (OOM-killed on load) | `88.72 ± 4.28`* | — *(reference)* | `100%` |

*\*Quality note: Standalone `Q4_K_XL` PPL reported `88.72 ± 4.28`, whereas `Mean PPL(base)` during `--kl-divergence` runs reported `72.82 ± 3.09` (reproduced across fresh `.kld` captures; documented in [`archive-mmap-baseline/day3-mmap-polluted.md`](./archive-mmap-baseline/day3-mmap-polluted.md)).*

---

## 2. Regime Analysis & Serving Quant Decision

1. **Why `--load-mode none` Exposed the Four True Hardware Regimes:**
   - Under default `mmap` (archived baseline), Linux double-buffered GPU weights inside the WSL2 page cache, collapsing even `Q2` and `IQ3` to `1.46–1.52 tok/s` (`10 tok/s` prefill) and hiding `Q4`'s `23.38 GiB` memory overflow behind `0.04 tok/s` SSD thrashing.
   - With `--load-mode none` and P-core pinning (`taskset -c 0-7`), `Q2_K_XL` jumped **~21× in decode (`1.46 → 31.14 tok/s`)** and **~42× in prefill (`10.0 → 418.1 tok/s`, and `494.4 tok/s` at `N=32`)**, while the three memory walls became unmistakable:
     - **Clean Fit (`UD-Q2_K_XL`, `12.67 GiB`):** Fits comfortably once balanced to `N=32` (`5,427 MiB` peak VRAM + `8,093 MiB` `CUDA_Host` RAM), leaving `714 MiB` free VRAM for Day 5 KV cache expansion.
     - **Borderline Double-Wall (`UD-IQ3_XXS`, `13.58 GiB`):** Extra `+0.91 GiB` of higher-precision dense/expert tensors pushes `N=34` to `5,787 MiB` VRAM + `8,625 MiB` Host RAM (`425 MiB` swap/disk paging during 3 repeats). Shifting even 1–2 more layers to GPU (`N=33..31` in [`iq3_fit_check.csv`](./iq3_fit_check.csv)) crosses the `5,885 MiB` WDDM VRAM ceiling and collapses decode from `26.94 → 21.43 → 7.11 tok/s`.
     - **Swap + WDDM Spill (`UD-Q3_K_XL`, `17.27 GiB`):** Allocates `6,240 MiB` on `CUDA0` (spilling over PCIe via WDDM) and `11,440 MiB` on `CUDA_Host` (exceeding `10.7 GiB` physical WSL2 RAM and churning `2.22 GiB` / `819k` pages of swap per probe), cutting prefill 10× (`40.2 tok/s`, `13.1 s` TTFT) and decode 5× (`6.21 tok/s`).
     - **Hard Virtual-Memory OOM (`UD-Q4_K_XL`, `23.38 GiB`):** Attempted `8,680 MiB` `CUDA0` + `15,258 MiB` `CUDA_Host` (`server_logs/quant_ladder_clean_3.log`), exceeding `VRAM + RAM + Swap` and triggering immediate VM OOM termination. (`bench/telemetry.py --check-model` and `bench/sweep.py` now block both `Q3` and `Q4` pre-launch under `--load-mode none`.)

2. **Serving Quant Selection — `UD-Q2_K_XL` Wins on Fit, Speed, AND Measured PPL/KLD:**
   - Between the only two rungs near our memory envelope (`UD-Q2_K_XL` vs. `UD-IQ3_XXS`), **`UD-Q2_K_XL` is strictly superior**:
     - **Better fit & speed:** `31.05–31.14 tok/s` tight variance with `714 MiB` VRAM headroom at `N=32` vs. `IQ3_XXS`'s `26.94 tok/s` with `425 MiB` swap paging and zero KV headroom (`5,787 MiB` VRAM).
     - **Better quality on WikiText-2:** Unsloth's Dynamic 2-bit imatrix recipe (`UD-Q2_K_XL`) keeps attention/shared/output tensors at high precision while allocating bits via imatrix sensitivity, achieving **lower Mean KLD vs. `Q4_K` (`0.9129` vs. `0.9781`)** and **significantly lower perplexity (`42.10` vs. `64.45`)** than `UD-IQ3_XXS`.

---

## 3. Check Yourself

**Why can a larger quant be only slightly slower in an MoE while it fits in RAM, yet collapse by 5×–500× once it outgrows RAM?**

While all weights fit in `VRAM + DDR4`, each decode token only reads the `~2.5B` active parameters (`6 / 256` routed experts + dense layers), so moving up one quant rung increases active memory bytes read per token by only ~10–30%. Once the **total `39.8B` parameter footprint** (`256 / 256` experts across layers) exceeds physical RAM, random expert routing across consecutive tokens continually faults cold pages from NVMe swap/storage (`~0.5–3 GB/s` with millisecond page-fault & PCIe/VM latency instead of `40.9 GB/s` DDR4 / `192 GB/s` GDDR6), turning a memory-bandwidth workload into an I/O-thrashing bottleneck.
