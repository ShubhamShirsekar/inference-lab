# Checkpoint 3 - Day 3 Quantization Benchmarks

**Date:** 2026-12-21; monitored speed reruns and fresh 50-chunk quality comparison added 2026-12-23
**Session:** Day 3 - quantization speed tests and memory-pressure investigation

## Progress so far

- **Day 0:** WSL2, CUDA, and llama.cpp setup was recorded as complete; preflight checks passed.
- **Day 1:** RAM bandwidth measured at 40.9 GB/s. A Qwen3.5-4B calibration benchmark recorded 2,898.90 +/- 259.97 tok/s prefill and 55.29 +/- 0.11 tok/s decode. The simple roofline estimate was about 71.1 tok/s, or 78% of that ceiling.
- **Day 2:** Flint model anatomy and KV-cache sizing were documented. The notes estimate about 230 MiB KV cache at 4K context. The detailed Day 2 memory accounting still needs reconciliation against raw server logs before treating all components as measured.
- **Day 3:** Speed tests for IQ3, Q2, Q3, and Q4 and a fresh 50-chunk PPL/KL comparison are recorded in [day3.md](../results/day3.md). The latest monitored speed reruns were substantially slower than some earlier runs and showed system-wide I/O and swap activity. The fresh quality run reproduced the earlier candidate results, but standalone-Q4 PPL still differs from comparison-run PPL(base); retain this as an open caveat.

## Day 3 benchmark summary

All completed tests used `-ngl 99 --n-cpu-moe 34 -fa 1 -p 512 -n 64 -r 2` on llama.cpp build `756aea708 (13132)`. The table shows the latest monitored speed reruns; earlier runs are preserved in [day3.md](../results/day3.md).

| Quant | Model size | Prefill `pp512` | Decode `tg64` |
|---|---:|---:|---:|
| IQ3_XXS | 13.58 GiB | 9.69 +/- 1.39 tok/s | 1.52 +/- 0.18 tok/s |
| Q2_K | 12.67 GiB | 10.02 +/- 0.79 tok/s | 1.46 +/- 0.09 tok/s |
| Q3_K | 17.27 GiB | 3.43 +/- 0.88 tok/s | 0.13 +/- 0.00 tok/s |
| Q4_K | 23.38 GiB | 3.66 +/- 0.04 tok/s | 0.04 +/- 0.00 tok/s |

These monitored speed results coincided with system I/O and swap activity, so treat them as run-specific rather than intrinsic quant speeds. Q2_K and IQ3_XXS had similar decode rates; Q3_K and Q4_K were much slower in this run.

The fresh 50-chunk comparison reproduced the previous candidate quality metrics:

### 50-chunk quality comparison

The comparison used a fresh Q4 reference, `results/q4-50-clean-20261223-002916.kld` (`n_ctx=512`, `batch_size=2048`, `n_seq=4`). The standalone Q4 PPL was `88.7170 +/- 4.27758`; the candidate runs still report `Mean PPL(base) = 72.823796 +/- 3.086369`. This discrepancy persisted with fresh logits.

| Quant | Mean PPL (reported +/-) | Mean KL vs Q4 (reported +/-) | RMS `Δp` (%) | Same top probability (%) | Decode `tg64` (tok/s) |
|---|---:|---:|---:|---:|---:|
| IQ3_XXS | 64.4483 +/- 2.7401 | 0.9781 +/- 0.0193 | 16.648 +/- 0.263 | 66.643 +/- 0.418 | 1.52 +/- 0.18 |
| Q2_K | 42.1023 +/- 1.5368 | 0.9129 +/- 0.0157 | 17.267 +/- 0.257 | 65.420 +/- 0.421 | 1.46 +/- 0.09 |
| Q3_K | 43.2112 +/- 1.6104 | 0.5934 +/- 0.0129 | 13.032 +/- 0.251 | 73.553 +/- 0.391 | 0.13 +/- 0.00 |

Q2_K remains provisional: it had the lowest measured candidate PPL and similar monitored decode speed to IQ3_XXS. Q3_K had the lowest KL and highest top-probability agreement, but much lower decode speed. The PPL-base discrepancy means the candidate PPL-to-base ratios are not conclusive.

## What the vmstat samples suggest

Three 15-second `vmstat 1 15` samples were captured during the diagnostic period and are preserved verbatim in [day3.md](../results/day3.md). They show:

- Very low free RAM (roughly 80-128 MiB) and about 10 GiB in cache.
- Heavy block input during the benchmark.
- Swap use rising across later samples, with intermittent swap-out (`so`) and mostly zero swap-in (`si`).
- CPU time not fully saturated in most rows.

Together these observations are consistent with memory and storage pressure while benchmarking. They do not prove a single cause. The first sample was taken during `pp512`; the phase for the next two was not specified.

The vmstat terminal prompt showed `/mnt/d/...`, but vmstat reports system-wide activity and its current directory does not identify the model file's location. The benchmark prompt and model download path were under `/root/inference-lab`.

## Key learning

Model file size, GPU memory use, and tokens per second are related but not interchangeable. The same quantization and offload settings can behave very differently when the machine is under memory or storage pressure. A benchmark result should therefore be recorded with its configuration and environment; an unexpectedly slow result should be investigated before being treated as an inherent property of the quant.

## Check yourself: MoE and RAM fit

**Question:** Why can a larger quant be only slightly slower in an MoE but dramatically slower once it no longer fits in RAM?

Flint has about 39.8B total parameters but activates roughly 2.5B per token, routing each token through only a subset of its experts. A larger quant increases the bytes in the weights, but each token still accesses only its active weights, so the slowdown can be modest while those weights are resident in RAM or its file cache. If the working set outgrows RAM and cached pages are repeatedly evicted, accesses can require storage reads or swap, which have much higher latency and lower bandwidth. Not fitting in VRAM alone does not imply storage I/O: CPU offload can keep weights in system RAM. The observed system-wide I/O and swap activity is consistent with memory pressure, but does not prove which reads came from the model.

## Remaining work

- Day 3's table and check-yourself response are now recorded. Keep the reproducible standalone-Q4 vs comparison-run base-PPL mismatch as an open caveat; another identical run is not currently indicated.
- Q2_K is the provisional Day 4 candidate, not a final serving-quant decision.
- Next planned experiment: Day 4 CPU MoE offload and thread tuning, starting with Q2_K.
