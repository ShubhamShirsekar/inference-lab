# Day 3 Results: Quantization Benchmarks

**Date:** 2026-12-21; monitored speed reruns and fresh 50-chunk quality comparison added 2026-12-23
**Model:** Flint v1.1, 39.79B parameters
**llama.cpp build:** `756aea708 (13132)`
**GPU:** NVIDIA GeForce RTX 4050 Laptop GPU, 6140 MiB reported by llama.cpp

## Benchmark setup

All completed runs used the same command shape, changing only the model variable:

```bash
llama-bench -m "$MODEL_<QUANT>" -ngl 99 --n-cpu-moe 34 -fa 1 -p 512 -n 64 -r 2
```

`pp512` is prompt processing for 512 tokens; `tg64` is generation of 64 tokens. Results below are llama-bench averages with its reported variation. The model sizes are from llama-bench and are in GiB.

## Speed-run history

| Quant variable | llama-bench quant label | Model size | `pp512` (tok/s) | `tg64` (tok/s) | Status |
|---|---|---:|---:|---:|---|
| `MODEL_IQ3` | IQ3_XXS, 3.0625 bpw | 13.58 GiB | 20.61 +/- 0.29 | 10.44 +/- 1.37 | Complete |
| `MODEL_Q2` | Q2_K - Medium | 12.67 GiB | 13.74 +/- 3.33 | 9.63 +/- 0.57 | Complete |
| `MODEL_Q3` | Q3_K - Medium | 17.27 GiB | 11.00 +/- 5.22 | 0.30 +/- 0.02 | Complete; initial run |
| `MODEL_Q3` | Q3_K - Medium | 17.27 GiB | 8.84 +/- 2.05 | 0.26 +/- 0.02 | Complete; diagnostic repeat |
| `MODEL_Q4` | Q4_K - Medium | 23.38 GiB | 5.56 +/- 0.35 | Not recorded | Initial run; interrupted with Ctrl+C during `tg64` |
| `MODEL_Q4` | Q4_K - Medium | 23.38 GiB | 2.95 +/- 0.24 | 0.04 +/- 0.01 | Complete; repeat added 2026-12-22 |

### Interpretation and caveats

- In the initial runs, IQ3 and Q2 had similar decode speeds; IQ3 was faster in both prefill and decode.
- Q3's decode result was extremely low on both runs. This is not enough to conclude that Q3 quantization itself causes the slowdown: the memory and I/O samples below show substantial system pressure during benchmarking.
- The Q4 repeat completed both tests, but its results were very slow. Its `pp512` result also differed substantially from the earlier run (2.95 vs 5.56 tok/s) despite the same reported command and build. Treat these as run-specific measurements, not a stable estimate of Q4 performance.
- A later monitored rerun completed Q2, IQ3, and Q3; a separate monitored Q4 rerun also completed. The consolidated table below uses those latest monitored speed results. They were much slower than some earlier runs, and the accompanying monitor logs show substantial system I/O and swap activity. This is evidence of resource pressure during those runs, not proof of a single cause.
- These are measurements at `--n-cpu-moe 34`, not optimized results for each quant. Offload tuning is a separate experiment.
- A fresh 50-chunk perplexity/KL comparison was completed against newly generated Q4 reference logits. Its candidate results reproduce the earlier comparison, while the standalone-Q4 vs comparison-run base-PPL discrepancy remains.

## 50-chunk quality comparison

The fresh comparison used `results/q4-50-clean-20261223-002916.kld` as the Q4 base, `--chunks 50`, `n_ctx=512`, `batch_size=2048`, and `n_seq=4`; its log is `results/ppl-kl-clean-20261223-002916.log`. The standalone Q4 reference run reported `PPL = 88.7170 +/- 4.27758`; the candidate KL runs each reported `Mean PPL(base) = 72.823796 +/- 3.086369`. These values reproduce the earlier results despite the fresh reference file. Keep the discrepancy visible; do not treat the candidate PPL-to-base ratios as settled. The `tg64` values in the quality table below are from earlier speed runs; the latest monitored speed results are in the consolidated table.

| Quant | Mean PPL (reported +/-) | Mean KL divergence vs Q4 (reported +/-) | RMS `Δp` (%) | Same top probability (%) | Earlier `tg64` (tok/s) |
|---|---:|---:|---:|---:|---:|
| IQ3_XXS | 64.4483 +/- 2.7401 | 0.9781 +/- 0.0193 | 16.648 +/- 0.263 | 66.643 +/- 0.418 | 10.44 +/- 1.37 |
| Q2_K | 42.1023 +/- 1.5368 | 0.9129 +/- 0.0157 | 17.267 +/- 0.257 | 65.420 +/- 0.421 | 9.63 +/- 0.57 |
| Q3_K | 43.2112 +/- 1.6104 | 0.5934 +/- 0.0129 | 13.032 +/- 0.251 | 73.553 +/- 0.391 | 0.26 +/- 0.02 (repeat) |

Q2_K remains the **provisional carry-forward candidate**: it had the lowest candidate PPL, and its latest monitored decode rate (1.46 tok/s) was close to IQ3_XXS (1.52 tok/s). Q3_K had the lowest KL divergence and highest top-probability agreement with Q4, but its latest monitored decode rate was 0.13 tok/s. The PPL(base) mismatch is reproducible with a fresh reference, so keep Q2 provisional and report the mismatch rather than treating PPL-to-base ratios as conclusive.

## Consolidated Day 3 deliverable

The speed columns use the latest monitored reruns: Q2, IQ3, and Q3 from `results/day3-speed-20261222-221752-RC2MfT/`, and Q4 from `results/q4-bench-20261222-203028.md`. Their monitor logs are `results/day3-speed-20261222-221752-RC2MfT/vmstat.log`, `results/day3-speed-20261222-221752-RC2MfT/nvidia-smi.csv`, and `results/q4-monitor-20261222-203043.md`. The PPL/KL columns use the fresh comparison above. These raw logs are in the WSL checkout at `~/inference-lab/results`; they are not automatically synced to the Windows checkout containing this document. The latest speed runs had substantial system I/O and swap activity; retain the earlier speed-run history above rather than averaging runs from different conditions.

| Quant | Size (GiB) | Effective BPW* | `pp512` (tok/s) | `tg64` (tok/s) | Mean KL vs Q4 | Mean PPL |
|---|---:|---:|---:|---:|---:|---:|
| IQ3_XXS | 13.58 | 2.93 | 9.69 +/- 1.39 | 1.52 +/- 0.18 | 0.978125 +/- 0.019348 | 64.448270 +/- 2.740090 |
| Q2_K | 12.67 | 2.74 | 10.02 +/- 0.79 | 1.46 +/- 0.09 | 0.912944 +/- 0.015679 | 42.102309 +/- 1.536804 |
| Q3_K | 17.27 | 3.73 | 3.43 +/- 0.88 | 0.13 +/- 0.00 | 0.593428 +/- 0.012853 | 43.211199 +/- 1.610404 |
| Q4_K (reference) | 23.38 | 5.05 | 3.66 +/- 0.04 | 0.04 +/- 0.00 | — (reference) | 88.7170 +/- 4.27758 |

*Effective BPW is calculated consistently from each GGUF's tensor payload: `8 × total tensor bytes / total tensor elements`. It differs from the nominal quant label printed for IQ3_XXS (`3.0625 bpw`); do not mix the two definitions in this table. The Q4 row's PPL is its standalone reference PPL. Candidate KL runs report `Mean PPL(base) = 72.823796 +/- 3.086369`, so the base-PPL discrepancy remains an open caveat.

## GPU memory observations during Q3

Windows `nvidia-smi` showed the following while the Q3 benchmark was running:

| Snapshot | VRAM used / total | GPU utilization | Driver model |
|---|---:|---:|---|
| 20:57:05 | 5875 / 6141 MiB | 10% | WDDM |
| 20:57:38 | 5893 / 6141 MiB | 4% | WDDM |

`nvidia-smi` listed no running processes in these WDDM snapshots. That process listing does not establish that the benchmark was not using VRAM.

## WSL memory and I/O observations

The active `.wslconfig` was reported as `memory=11GB`, `processors=12`, `swap=4GB`, with `autoMemoryReclaim=disabled`. WSL reported about 10 GiB of memory. A separate `free -h` snapshot showed 10 GiB total, 990 MiB used, 9.8 GiB buff/cache, 9.7 GiB available, and 158 MiB swap used.

## Check yourself

**Why can a larger quant be only slightly slower in an MoE but dramatically slower once it no longer fits in RAM?**

Flint has about 39.8B total parameters but activates roughly 2.5B per token, routing each token through only a subset of its experts. A larger quant increases the bytes in the weights, but each token still accesses only its active weights, so the slowdown can be modest while those weights are resident in RAM or its file cache. If the working set outgrows RAM and cached pages are repeatedly evicted, accesses can require storage reads or swap, whose latency and bandwidth are much worse.
