# Day 5 Results: KV Cache Sizing, Flash Attention & KV Quantization (Clean `--load-mode none`)

**Model:** Flint v1.1 `UD-Q2_K_XL` (`12.67 GiB`, `39.79B` total / `~2.5B` active, `14` full-attn + `35` SWA layers)  
**Base Config (Day 4 Winner):** `--load-mode none -fit off --cache-ram 0 -lv 4 --parallel 1 -ngl 99 --n-cpu-moe 32 -t 8 -b 2048 -ub 512`, P-cores pinned (`taskset -c 0-7`)  
**Probe:** `2,048`-token prompt, `64`-token generation, 1 warm-up + 3 timed repeats per combo  
**Quality Check:** `llama-perplexity` over `50` WikiText-2 chunks (`25,600` tokens) comparing `q8_0` KV and `q4_0` KV directly against `UD-Q2_K_XL` `f16` KV logits  
**Raw Data:** [`kvcache_clean.csv`](./kvcache_clean.csv) | **Server Logs:** [`server_logs/kvcache_clean_*.log`](./server_logs/) | **Archived Pre-Audit Run:** [`archive-mmap-baseline/kvcache-mmap.csv`](./archive-mmap-baseline/kvcache-mmap.csv)

---

## 1. Headline Deliverable: Max Usable Context vs. KV Type (6 GB RTX 4050)

| KV Type (`-ctk` / `-ctv`) | Flash Attn | Max Clean Context (`--parallel 1`) | KV Buffer @ Max Clean `CTX` | Peak VRAM @ Max Clean `CTX` | `2048`-tok Prefill / TTFT @ Max `CTX` | Decode Med `[min..max]` @ Max `CTX` | Next Context Rung (VRAM Failure Mode) | Mean KLD vs. `f16` KV | Top-1 Token Agreement vs. `f16` KV |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: | :--- | ---: | ---: |
| `f16 / f16` *(no FA)* | `off` | **`4,096`** | `199.5 MiB` | `5,601 MiB` | `540.3 tok/s` (`3.83 s`) | `29.92` `[27.84..31.39]` | `16,384`: `1,106.5 MiB` compute buffer hits `5,905 MiB` WDDM spill (`24.94 tok/s`, up to `9.92 s` TTFT) | `0` *(ref)* | `100%` |
| `f16 / f16` | `on` | **`16,384`** | `535.5 MiB` | `5,747 MiB` | **`638.0 tok/s`** (**`3.24 s`**) | **`30.75`** `[30.48..30.77]` | `32,768`: `983.5 MiB` KV hits `5,877 MiB` WDDM spill (`81.8 tok/s` pp / `25.3 s` TTFT, `9.15 tok/s` tg) | `0` *(ref)* | `100%` *(PPL `42.10`)* |
| **`q8_0 / q8_0`** *(Default Winner)* | **`on`** | **`32,768`** *(2× `f16`)* | **`522.5 MiB`** | **`5,757 MiB`** *(`5,503` @ 16K)* | **`621.4 tok/s`** (**`3.33 s`**) | **`29.81`** `[29.81..30.34]` | `65,536`: `998.5 MiB` KV hits `5,859 MiB` WDDM spill (`73.6 tok/s` pp / `28.1 s` TTFT, `9.99 tok/s` tg) | **`0.1162`** *(med `0.0127`)* | **`89.33%`** *(RMS $\Delta p$ `5.66%`)* |
| `q4_0 / q4_0` *(Long-Ctx Mode)* | `on` | **`65,536`** *(4× `f16`)* | **`528.6 MiB`** | **`5,795 MiB`** *(`5,511` @ 32K)* | **`606.1 tok/s`** (**`3.42 s`**) | **`29.39`** `[28.76..30.40]` | Fits full `64K` inside `6 GB` VRAM (`30.52 tok/s` @ `32K`) | `0.3406` *(med `0.0654`)* | `79.31%` *(RMS $\Delta p$ `9.79%`)* |

---

## 2. Full 14-Combo Sweep Table (`kvcache_clean.csv`)

| `#` | `-fa` | `-ctk` / `-ctv` | `-c` | `KV` Buffer (MiB) | `CUDA0` Compute (MiB) | Peak VRAM (MiB) | Prefill Med (tok/s) | `2048`-tok TTFT Med `[min..max]` (s) | Decode Med `[min..max]` (tok/s) | Audit / Hardware Verdict |
| :-: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :--- |
| 0 | `off` | `f16 / f16` | `4,096` | `199.50` | `314.51` | `5,601` | `540.3` | `3.832` `[3.604..3.849]` | `29.92` `[27.84..31.39]` | Clean VRAM, `+127 MiB` compute vs FA |
| 1 | `off` | `f16 / f16` | `16,384` | `535.50` | **`1,106.51`** | **`5,905`** | `389.0` | `5.329` `[4.462..9.916]` | `24.94` `[21.89..27.26]` | **`VRAM_NEAR_CEILING_SYSMEM_RISK`** (un-tiled score matrix!) |
| 2 | `on` | `f16 / f16` | `4,096` | `199.50` | `187.27` | `5,399` | `583.6` | `3.546` `[3.345..3.830]` | `29.23` `[21.08..30.60]` | Clean (`-202 MiB` VRAM vs `-fa off`) |
| 3 | `on` | `f16 / f16` | `16,384` | `535.50` | `199.27` | `5,747` | **`638.0`** | **`3.244`** `[3.008..3.271]` | **`30.75`** `[30.48..30.77]` | Max clean `f16` context (`-907 MiB` compute vs `-fa off`) |
| 4 | `on` | `f16 / f16` | `32,768` | **`983.50`** | `215.27` | **`5,877`** | **`81.8`** | **`25.255`** `[24.629..25.543]` | **`9.15`** `[8.40..9.46]` | **WDDM PCIe spillover cliff** (`8×` slower pp, `3.4×` slower tg) |
| 5 | `on` | `q8_0 / q8_0` | `4,096` | `105.98` | `187.27` | `5,313` | `614.3` | `3.369` `[3.112..3.483]` | `29.41` `[29.40..30.17]` | Clean (`828 MiB` free VRAM) |
| 6 | `on` | `q8_0 / q8_0` | `16,384` | `284.48` | `199.27` | `5,503` | `633.1` | `3.269` `[3.193..3.339]` | `29.90` `[28.63..30.12]` | **Sweet spot for multi-slot (`638 MiB` free VRAM)** |
| 7 | `on` | `q8_0 / q8_0` | `32,768` | `522.48` | `215.27` | `5,757` | `621.4` | `3.330` `[3.047..3.421]` | `29.81` `[29.81..30.34]` | **Max clean `q8_0` single-slot context** |
| 8 | `on` | `q8_0 / q8_0` | `65,536` | **`998.48`** | `~247` | **`5,859`** | **`73.6`** | **`28.099`** `[26.688..29.236]` | **`9.99`** `[9.15..10.17]` | **WDDM PCIe spillover cliff** (`8.5×` slower pp, `3×` slower tg) |
| 9 | `on` | `q4_0 / q4_0` | `4,096` | `56.11` | `187.27` | `5,263` | `610.1` | `3.390` `[3.197..3.406]` | `30.02` `[29.69..30.57]` | Clean (`878 MiB` free VRAM) |
| 10 | `on` | `q4_0 / q4_0` | `16,384` | `150.61` | `199.27` | `5,369` | `604.8` | `3.423` `[3.190..3.445]` | `30.68` `[30.43..30.71]` | Clean (`772 MiB` free VRAM, `0.22 MiB` pgpgin) |
| 11 | `on` | `q4_0 / q4_0` | `32,768` | `276.61` | `215.27` | `5,511` | `612.6` | `3.375` `[3.246..3.502]` | `30.52` `[28.83..30.63]` | Clean (`630 MiB` free VRAM, `0.79 MiB` pgpgin) |
| 12 | `on` | `q4_0 / q4_0` | `65,536` | `528.61` | `~247` | `5,795` | `606.1` | `3.416` `[3.174..3.456]` | `29.39` `[28.76..30.40]` | **Full `64K` context inside `6 GB` VRAM @ `29.4 tok/s`** |
| 13 | `on` | `q8_0 / q4_0` | `16,384` | `217.55` | `199.27` | `5,435` | `606.0` | `3.412` `[3.210..3.443]` | `29.68` `[29.63..29.73]` | **`WARN`**: uncompiled asymmetric CUDA FA kernel (`f16` conversion fallback) |

---

## 3. KV Quantization Quality Analysis (`50` WikiText-2 Chunks vs. `UD-Q2_K_XL` `f16` KV)

| KV Config | Standalone / `PPL(Q)` | `Mean PPL(Q) - PPL(base)`* | `Cor(ln PPL)` | Mean KLD vs. `f16` KV | Median KLD | `99%` KLD | RMS $\Delta p$ | Same Top-1 Token (`Same top p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`f16 / f16`** *(Base)* | `42.1023 ± 1.5368` | `0.0000` *(base `40.3283`)* | `100.00%` | `0` | `0` | `0` | `0.00%` | `100.00%` |
| **`q8_0 / q8_0`** | `41.6949 ± 1.5253` | `+1.3666 ± 0.3494` | **`97.48%`** | **`0.1162 ± 0.0048`** | **`0.0127`** | **`2.3414`** | **`5.66%`** | **`89.33 ± 0.27%`** |
| **`q4_0 / q4_0`** | `41.0619 ± 1.4878` | `+0.7336 ± 0.4910` | `94.40%` | `0.3406 ± 0.0091` | `0.0654` | `5.4039` | `9.79%` | `79.31 ± 0.36%` |

*\*Note: As documented on Day 3, `llama-perplexity` reports `42.1023` in standalone perplexity mode and `Mean PPL(base) = 40.3283` inside `--kl-divergence` aggregator statistics. Notably, while `q4_0` KV shows a slightly smaller noisy PPL shift on this 2-bit-weight model, **KL divergence and Top-1 token agreement tell the true fidelity story**: `q4_0` KV produces **~3× higher Mean KLD (`0.3406` vs. `0.1162`)**, **5.1× higher Median KLD (`0.0654` vs. `0.0127`)**, and flips **more than twice as many greedy top-1 tokens (`20.7%` flips vs. `10.7%`)** compared to `q8_0` KV.*

---

## 4. Systems Insights & `configs/tuned.env` Update

1. **Flash Attention (`-fa on`) Saved `907 MiB` of Compute Buffer VRAM at `16K`:**
   - With `-fa off` at `-c 16384`, materializing the full `Q × K^T` score tensor inflated `CUDA0 compute buffer` from `199.27 MiB` to **`1,106.51 MiB`**, pushing VRAM into WDDM spillover (`5,905 MiB`) and hurting TTFT by `+64%`. Enabling `-fa on` tiled attention in SRAM, keeping compute buffers under `250 MiB` even at `64K`.
2. **Exact KV Buffer Scaling Matches Day 2's `1,280`-Cell SWA Formula to the Byte:**
   - Every measured `kv_buf_mib` in `kvcache_clean.csv` equals `(14 × CTX + 35 × 1280) × 1024 × bytes_per_elem`:
     - `f16` (`2.0 B`): `199.50 MiB` (`4K`), `535.50 MiB` (`16K`), `983.50 MiB` (`32K`).
     - `q8_0` (`34/32 B`): `105.98 MiB` (`4K`), `284.48 MiB` (`16K`), `522.48 MiB` (`32K`), `998.48 MiB` (`64K`).
     - `q4_0` (`18/32 B`): `56.11 MiB` (`4K`), `150.61 MiB` (`16K`), `276.61 MiB` (`32K`), `528.61 MiB` (`64K`).
   - Whenever total `KV` crossed **`~550 MiB`** (`983.5 MiB` at `32K f16` or `998.5 MiB` at `64K q8_0`), total `CUDA0` crossed the `5,885 MiB` WDDM threshold and spilled over PCIe, collapsing prefill `8×` (`~625 → ~75 tok/s`) and decode `3×` (`~30 → ~9.5 tok/s`).
3. **Asymmetric K/V Kernel Trap Confirmed (`[13]`):**
   - `-ctk q8_0 -ctv q4_0` triggered `W ggml_cuda_flash_attn_ext_vec: no FlashAttention vector kernel compiled for K/V types q8_0-q4_0, converting K and V to f16 instead (slow)` (caught automatically by `telemetry.py` as `audit_status=WARN`). Stick strictly to compiled symmetric pairs (`q8_0/q8_0` or `q4_0/q4_0`).
4. **Updated [`../configs/tuned.env`](../configs/tuned.env):**
   - Locked **`FA=on`**, **`CTK=q8_0`**, **`CTV=q8_0`**, with **`CTX=16384; PARALLEL=4`** (`4,096` tokens/slot, `~424 MiB` total KV including 4× SWA windows $\rightarrow$ `~5,640 MiB` peak VRAM) for Day 6 multi-slot continuous-batching tests, and documented single-slot overrides (`CTX=32768; PARALLEL=1` on `q8_0`, or `CTX=65536; PARALLEL=1` on `q4_0`).

---

## 5. Check Yourself

**If you double `--parallel` (e.g., from `1` to `2` slots), what exactly doubles — and what depends on how `-c` is set?**

- **If `-c` specifies total server context (`llama-server` default, where `-c 16384 --parallel 2` splits the non-SWA pool into `8,192` tokens/slot):** the **14 non-SWA full-attention layers stay constant** (`16,384` total cells), **but the 35 sliding-window (SWA) ring buffers double** (`2 × 1,280` cells instead of `1 × 1,280`, because each concurrent slot needs its own independent local `513`-token sliding window), and active per-sequence state/slot metadata doubles.
- **If you want to keep per-slot context fixed (e.g., `16,384` tokens *per user* across `2` users, requiring `-c 32768 --parallel 2`):** **both** the `14`-layer non-SWA KV buffer **and** the `35`-layer SWA ring buffers **double** (`2 × 284.48 MiB = 568.96 MiB` in `q8_0`).
