# Checkpoint 3 - Day 3 Quantization Benchmarks

**Date:** 2026-12-21; Q4 repeat and preliminary quality comparison added 2026-12-22
**Session:** Day 3 - quantization speed tests and memory-pressure investigation

## Progress so far

- **Day 0:** WSL2, CUDA, and llama.cpp setup was recorded as complete; preflight checks passed.
- **Day 1:** RAM bandwidth measured at 40.9 GB/s. A Qwen3.5-4B calibration benchmark recorded 2,898.90 +/- 259.97 tok/s prefill and 55.29 +/- 0.11 tok/s decode. The simple roofline estimate was about 71.1 tok/s, or 78% of that ceiling.
- **Day 2:** Flint model anatomy and KV-cache sizing were documented. The notes estimate about 230 MiB KV cache at 4K context. The detailed Day 2 memory accounting still needs reconciliation against raw server logs before treating all components as measured.
- **Day 3:** Quantization speed tests are recorded for IQ3, Q2, Q3, and Q4. The first Q4 decode run was interrupted; a later repeat completed, but was extremely slow. A preliminary one-chunk PPL/KL comparison against Q4 is now recorded; a larger evaluation is still needed. Full results and raw vmstat captures are in [day3.md](../results/day3.md).

## Day 3 benchmark summary

All completed tests used `-ngl 99 --n-cpu-moe 34 -fa 1 -p 512 -n 64 -r 2` on llama.cpp build `756aea708 (13132)`.

| Quant | Model size | Prefill `pp512` | Decode `tg64` |
|---|---:|---:|---:|
| IQ3_XXS | 13.58 GiB | 20.61 +/- 0.29 tok/s | 10.44 +/- 1.37 tok/s |
| Q2_K | 12.67 GiB | 13.74 +/- 3.33 tok/s | 9.63 +/- 0.57 tok/s |
| Q3_K, first run | 17.27 GiB | 11.00 +/- 5.22 tok/s | 0.30 +/- 0.02 tok/s |
| Q3_K, diagnostic repeat | 17.27 GiB | 8.84 +/- 2.05 tok/s | 0.26 +/- 0.02 tok/s |
| Q4_K, initial run | 23.38 GiB | 5.56 +/- 0.35 tok/s | Incomplete; interrupted |
| Q4_K, repeat (2026-12-22) | 23.38 GiB | 2.95 +/- 0.24 tok/s | 0.04 +/- 0.01 tok/s |

IQ3 is the fastest completed quant by decode rate. The one-chunk quality comparison gives Q2_K the lowest PPL of the candidates, close to Q3_K, while Q3_K has the lowest KL divergence against the Q4 reference. Given the measured decode rates, Q2_K is the provisional carry-forward candidate; this is not a final choice because the comparison covers only one chunk. The Q4 repeat was very slow and its prefill rate differed substantially from the initial run. The available measurements do not establish whether memory pressure or another run-specific condition caused the low Q3/Q4 results.

### Preliminary quality comparison (one chunk)

The comparison used `results/q4-smoke.kld` as the Q4 reference (`n_ctx=512`, `batch_size=2048`, `n_seq=4`). Q4 base PPL was `44.0382 +/- 13.5057`.

| Quant | Mean PPL (reported +/-) | Mean KL vs Q4 (reported +/-) | Decode `tg64` (tok/s) |
|---|---:|---:|---:|
| IQ3_XXS | 34.6828 +/- 10.0936 | 0.9007 +/- 0.1531 | 10.44 +/- 1.37 |
| Q2_K | 25.7134 +/- 6.5839 | 0.8059 +/- 0.1159 | 9.63 +/- 0.57 |
| Q3_K | 26.1264 +/- 6.9020 | 0.4824 +/- 0.0731 | 0.26 +/- 0.02 (repeat) |

The single-chunk sample and large reported variation make the PPL ranking preliminary. Q2_K is carried into Day 4 because it combines near-IQ3 decode speed with a lower observed PPL; Q3_K's lower KL is a quality signal but comes with extremely low measured throughput.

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

## Remaining work

- A Q4 repeat now has a completed decode result (`0.04 +/- 0.01 tok/s`); the initial Q4 decode run was interrupted. The large difference between Q4 prefill runs and the low decode rate warrant a controlled repeat before drawing conclusions.
- A one-chunk quant quality evaluation is complete; rerun with more chunks and controlled conditions before treating its quality ranking as final.
- Day 3 results are useful but partial; Q2_K is the provisional Day 4 candidate, not a final serving-quant decision.
- Next planned experiment: Day 4 CPU MoE offload and thread tuning, starting with Q2_K.
