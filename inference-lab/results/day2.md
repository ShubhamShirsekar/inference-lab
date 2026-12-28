# Day 2 Results: Model Anatomy & Clean Memory Accounting

**Models Inspected:** Flint v1.1 `UD-Q2_K_XL` (`12.67 GiB`, primary serving rung) & `UD-IQ3_XXS` (`13.58 GiB`, borderline rung)  
**Architecture:** `flint` — `39.79B` total params (`~2.5B` active/tok), `49` blocks (`2` leading dense + `47` MoE), `256` routed experts (`6` active/tok, `ffn=512`), `2` shared experts (`shared_ffn=1024`), `32` Q heads / `4` KV heads (`head_dim=128`, 8× GQA), `35` sliding-window layers (`window=513`) + `14` full-attention layers (`context_length=262,144`)  
**Verification Sources:** `bench/gguf_summary.py`, `bench/kv_calc.py`, `bench/telemetry.py` (`--load-mode none -lv 4`), [`server_logs/offload_clean_q2_8.log`](./server_logs/offload_clean_q2_8.log)  
**Archived Pre-Audit Draft:** [`archive-mmap-baseline/day2-unverified.md`](./archive-mmap-baseline/day2-unverified.md)

---

## 1. GGUF Tensor Anatomy (`bench/gguf_summary.py`)

| Tensor Bucket | Param Count | `UD-Q2_K_XL` Size (`%`) | `UD-IQ3_XXS` Size (`%`) | Per-Token Execution Role |
| :--- | :---: | :---: | :---: | :--- |
| **Routed experts** (`blk.N.ffn_{down,gate,up}_exps`) | `37.85 B` | **`11.38 GiB`** (`89.8%`) | **`12.03 GiB`** (`88.6%`) | Sparse: only **`6 / 256` (`2.34%`)** read per token (`~248 MiB/layer` avg in `Q2`, `~262 MiB/layer` in `IQ3`) |
| **Attention** (`blk.N.attn_{q,k,v,output}`) | `0.92 B` | **`0.55 GiB`** (`4.4%`) | **`0.71 GiB`** (`5.2%`) | Dense: 100% read every token (kept at `q5_K`/`q6_K`/`q8_0` by Unsloth Dynamic) |
| **Output head** (`output.weight`) | `0.31 B` | **`0.23 GiB`** (`1.9%`) | **`0.23 GiB`** (`1.7%`) | Dense: 100% read per generated token (`~6.4 BPW`) |
| **Shared experts** (`blk.N.ffn_*_shexp`) | `0.30 B` | **`0.21 GiB`** (`1.6%`) | **`0.23 GiB`** (`1.7%`) | Dense: 100% read every token across all 47 MoE layers |
| **Token embeddings** (`token_embd.weight`) | `0.31 B` | **`0.16 GiB`** (`1.3%`) | **`0.23 GiB`** (`1.7%`) | Lookup table (`150,144 × 2,048`): **storage cost only** (`4 KiB` row lookup per token, not dense bandwidth) |
| **Other** (norms, router `ffn_gate_inp`, 2 dense FFNs) | `0.10 B` | **`0.14 GiB`** (`1.1%`) | **`0.15 GiB`** (`1.1%`) | Dense: 100% read every token (`f32` norms + router + leading dense blocks) |
| **Total GGUF Payload** | **`39.79 B`** | **`12.67 GiB`** (`100%`) | **`13.58 GiB`** (`100%`) | **Active bytes read/tok (`Q2`):** `0.55 + 0.23 + 0.21 + 0.14 + (6/256)×11.38` ≈ **`1.40 GiB` (`1.50 GB`)** |

---

## 2. KV Cache Accounting: `kv_calc.py` Prediction vs. `llama-server` Allocation

### Theoretical Scaling (`bench/kv_calc.py`, 1 Slot)

| Context (`-c`) | KV Type | Naive No-SWA (`49` layers) | SWA-Aware Theory (`14` full + `35 × 513` SWA) | SWA Memory Savings |
| ---: | :---: | ---: | ---: | :---: |
| `4,096` | `f16` / `q8_0` / `q4_0` | `0.383` / `0.203` / `0.108 GiB` | `0.144` / `0.076` / `0.040 GiB` | **2.66×** |
| `16,384` | `f16` / `q8_0` / `q4_0` | `1.531` / `0.813` / `0.431 GiB` | `0.472` / `0.251` / `0.133 GiB` | **3.24×** |
| `32,768` | `f16` / `q8_0` / `q4_0` | `3.062` / `1.627` / `0.861 GiB` | `0.909` / `0.483` / `0.256 GiB` | **3.37×** |
| `262,144` | `f16` / `q8_0` / `q4_0` | `24.500` / `13.016` / `6.891 GiB` | `7.034` / `3.737` / `1.978 GiB` | **3.48×** |

### Exact Gap Reconciliation at `-c 4096, f16` (`147.07 MiB` Predicted vs. `199.50 MiB` Actual)

| KV Sub-Buffer | `kv_calc.py` Predicted | `llama-server` Actual (`-lv 4`) | Gap | Exact Cause |
| :--- | ---: | ---: | ---: | :--- |
| **Non-SWA Full Attention (`14` layers)** | `112.00 MiB` (`4,096` cells) | **`112.00 MiB`** (`K: 56.0 + V: 56.0`) | **`0.00 MiB`** | Exact byte-for-byte match (`14 × 4096 × 2 × 4 × 128 × 2 B`) |
| **SWA Ring Buffer (`35` layers)** | `35.07 MiB` (`513` cells) | **`87.50 MiB`** (`1,280` cells, `K: 43.75 + V: 43.75`) | **`+52.43 MiB`** | `llama_kv_cache_iswa` pads SWA capacity above `n_swa + n_ubatch` (`513 + 512` $\rightarrow$ **`1,280` cells**) so a full `512`-token micro-batch (`-ub 512`) never overwrites live sliding-window keys mid-batch |
| **Total KV Cache (`CUDA0`)** | **`147.07 MiB`** (`0.144 GiB`) | **`199.50 MiB`** (`0.195 GiB`) | **`+52.43 MiB`** | Constant fixed SWA ring-buffer padding (`+52.43 MiB` in `f16`, `+27.85 MiB` in `q8_0`, `+14.75 MiB` in `q4_0`) |

---

## 3. Full End-to-End Memory Reconciliation (`UD-Q2_K_XL`, `--load-mode none`, `N_CPU_MOE=32`, `-c 4096`)

| Memory Region | Predicted / Budgeted | Measured (`telemetry.py` + `nvidia-smi`) | Gap / Margin | Explanation |
| :--- | :---: | :---: | :---: | :--- |
| **Model Weights (`CUDA0` + `CUDA_Host`)** | `12.67 GiB` (`12,975.7 MiB` GGUF) | **`4,882.76 + 8,092.95 = 12,975.71 MiB`** | **`0.00 MiB`** | `15` MoE layers + all dense/attn/shared/output on `CUDA0`; `32` MoE routed-expert layers pinned in `CUDA_Host` RAM |
| **`CPU_Mapped` (`mmap` Page Cache)** | `0.00 MiB` (`--load-mode none`) | **`0.00 MiB`** | **`0.00 MiB`** | Eliminates the `12.67 GiB` WSL2 page-cache double-buffering trap (Checkpoint 5) |
| **Tracked `CUDA0` Allocations** | `~5.27 GiB` (`model + KV + compute`) | **`5,269.53 MiB`** (`4882.8 + 199.5 + 187.3`) | — | `llama.cpp` internal allocator total (`common_memory_breakdown_print`) |
| **Peak Active GPU VRAM (`nvidia-smi`)** | $\le 5,885\text{ MiB}$ (`6141 - 256` reserve) | **`5,427 MiB`** / `6,141 MiB` | **`714 MiB` free** (`458 MiB` below WDDM cliff) | `+157.5 MiB` above `llama.cpp` self-buffers is active CUDA driver context + cuBLAS/FlashAttention workspace |
| **WSL2 Host RAM (`CUDA_Host` total)** | $\le 8,697\text{ MiB}$ (`8.49 GiB` after `1.0 GiB` reserve) | **`8,114.80 MiB`** (`8093.0 + 21.3 + 0.6`) | **`+582 MiB` margin** above `1.0 GiB` OS reserve | Leaves OS + CLI processes comfortable inside `10,953 MiB` total WSL2 RAM (`0 MiB` swap used at idle) |

### Pre-Launch Fit Gate Verdicts (`python bench/telemetry.py --check-model`, Reserves: `1.0 GiB` RAM / `0.25 GiB` VRAM)
- **`UD-Q2_K_XL` (`12.67 GiB`):** **`PASS` (`FIT_OK`)** — `+1.57 GiB` headroom above reserves for CUDA context, KV cache, and compute buffers.
- **`UD-IQ3_XXS` (`13.58 GiB`):** **`WARN` (`TIGHT_FIT_PAGING_RISK`)** — weights fit inside `14.24 GiB` usable `VRAM + RAM`, but `< 1.0 GiB` (`~676 MiB`) remains for CUDA context + KV + compute buffers, predicting minor swap pressure.
- **`UD-Q3_K_XL` (`17.27 GiB`):** **`FAIL` (`PREFLIGHT_OOM_BLOCKED`)** — exceeds usable `VRAM + RAM` by `3.03 GiB`.
- **`UD-Q4_K_XL` (`23.38 GiB`):** **`FAIL` (`HARD_VM_OOM_BLOCKED`)** — exceeds usable `VRAM + RAM` by `9.14 GiB` and exceeds total `VRAM + RAM + Swap` combined.

---

## 4. Check Yourself

**The `IQ3_XXS` / `Q2_K_XL` GGUF is `12.7–13.6 GiB` on disk, yet active weights per token are `~1.4 GiB`. Why isn't single-token decode speed set by `12.7–13.6 GiB`?**

In a sparse Mixture-of-Experts model, **`89.8%` (`11.38 GiB`)** of the file consists of `256` routed experts per MoE layer, of which the router activates only **`6` (`2.34%`)** for any single token, and token embeddings (`0.16 GiB`) are a single-row O(1) lookup rather than a dense matrix multiply. Single-token decode is memory-bandwidth-bound on the **active working set read per forward pass (`~1.40 GiB` / `1.50 GB`)**, while the full `12.67 GiB` file size determines **capacity fit** (whether all `256` experts stay resident in `VRAM + RAM` without SSD paging as different tokens route to different experts).
