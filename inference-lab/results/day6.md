# Day 6 Results: Batching, Slots & Prefix Caching (Flint `UD-Q2_K_XL`)

**Base config (Day 4/5):** `--load-mode none -fit off -ngl 99 --n-cpu-moe 32 -t 8 -fa on -ctk q8_0 -ctv q8_0`, P-cores pinned (`taskset -c 0-7`).
**Raw data:** [`batching_clean.csv`](./batching_clean.csv) | `loadtest_slots4_*.json` | `loadtest_prefix-off_*.json` | `loadtest_prefix-on_*.json`

> [!WARNING]
> **Paging caveat.** The strict `--max-pgpgin-kb 0` gate flagged every row `CONTAMINATED_PAGING`. The sweep's disk reads were mostly 3-64 MiB (three outliers of 177, 284 and 64 MiB are in non-winning rows), with `pswpin = pswpout = 0` on all rows. Day 4/5 runs read about 0.2-0.8 MiB. The TTFT differences below are 1.4x-3.3x, far larger than this noise, but a confirmation rerun of the top combinations on a quiet machine is still recommended. The loadtests were also flagged.

---

## 1. `-b` / `-ub` sweep (2,048-token prompt, 3 repeats, 1 slot)

| `-b` | `-ub` | TTFT med (s) | Prefill (tok/s) | Decode (tok/s) | Peak VRAM (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | **1024** | **2.34** | **886** | 28.9 | 5,457 |
| 1024 | 1024 | 2.35 | 884 | 29.2 | 5,457 |
| 4096 | 1024 | 2.36 | 879 | 28.8 | 5,457 |
| 512 | 512 | 3.27 | 638 | 27.9 | 5,377 |
| 2048 | 512 *(old default)* | 3.42 | 611 | 29.3 | 5,377 |
| 2048 | 256 | 5.43 | 382 | 25.3 | 5,335 |
| 2048 | 128 | 7.81 | 265 | 29.2 | 5,345 |

(Rows for `-b 512/1024/4096` at other `-ub` match their `-b 2048` counterparts within about 3%.)

**Winner:** `-b 2048 -ub 1024`. TTFT is 3.3x faster than `-ub 128` and 1.46x faster than `-ub 512`, for +80 MiB VRAM. Decode is unchanged (about 29 tok/s). Once `-b >= -ub`, the value of `-b` makes no difference. `-ub` is capped by `-b`, so `-b 512 -ub 1024` is effectively `-ub 512`.

**Why:** every micro-batch re-reads the CPU-side expert weights from RAM, so fewer, bigger micro-batches amortize that read. A 2K prompt at `-ub 128` needs 16 passes; at `-ub 1024` it needs 2.

## 2. Concurrency (`--parallel 4`, `-c 16384`, 512-tok prompt, 128-tok gen, 12 req/level)

| Clients | Aggregate (tok/s) | Per-user decode (tok/s) | TTFT p50 (s) | E2E p50 (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 25.2 | 30.1 | 0.88 | 5.1 |
| 2 | 31.6 | 19.2 | 1.41 | 8.1 |
| 4 | 33.6 | 10.6 | 3.16 | 15.2 |

Peak VRAM `5,775 MiB` (of `6,141`). 4 clients give only **1.34x** the aggregate of 1 client. MoE batching is "less free": different tokens route to different experts, so a larger batch reads more distinct expert weights, and decode is bound by weight reads. **2 clients** is the sweet spot (87% of the 4-client aggregate at 19 tok/s per user).

## 3. Prefix caching (1,024-token shared prefix, 12 req/level)

| Clients | Cache | Aggregate (tok/s) | TTFT p50 (s) | TTFT p95 (s) |
| ---: | :---: | ---: | ---: | ---: |
| 1 | off | 19.9 | 1.91 | 2.22 |
| 1 | **on** | 23.5 | **0.90** | 1.04 |
| 4 | off | 24.8 | 6.25 | 8.91 |
| 4 | **on** | 32.7 | **3.38** | 3.62 |

Caching halves single-client TTFT (-53%) and cuts 4-client p50 by 46% and p95 by 59%. Decode per user is unchanged. Always send `cache_prompt: true` for chat/agent workloads with a shared system prompt.

## 4. Self-check: why does TTFT blow up before decode speed when clients exceed slots?

Decode is shared: every active slot advances one token per step, so decode speed degrades gradually as `1/N`. A request that arrives when all slots are busy is not decoded at all; it **queues** until a slot frees, so it waits for an entire previous generation to finish before its prefill even starts. That wait shows up entirely in TTFT, while the decode speed of the running requests hasn't changed.

## 5. Updated profile and targets

- `configs/tuned.env`: `UBATCH=1024`.
- **Lab target (agreed):** >= **128K context**, **2 clients**, **~30 tok/s** decode, after all other optimizations. Long-context (`bench/grids/longctx.json`, `--n-cpu-moe` 32-38, q4_0 KV, needle test) is a later add-on. Flint's trained context is 262,144, so 1M is out of scope.
- **Suggested serving default for 2 users:** `--parallel 2`, `-c 16384` (8,192 tok/slot) until the long-context work is done, with `cache_prompt: true`.
