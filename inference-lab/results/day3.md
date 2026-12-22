# Day 3 Results: Quantization Benchmarks

**Date:** 2026-12-21; Q4 repeat and 50-chunk quality comparison added 2026-12-22
**Model:** Flint v1.1, 39.79B parameters
**llama.cpp build:** `756aea708 (13132)`
**GPU:** NVIDIA GeForce RTX 4050 Laptop GPU, 6140 MiB reported by llama.cpp

## Benchmark setup

All completed runs used the same command shape, changing only the model variable:

```bash
llama-bench -m "$MODEL_<QUANT>" -ngl 99 --n-cpu-moe 34 -fa 1 -p 512 -n 64 -r 2
```

`pp512` is prompt processing for 512 tokens; `tg64` is generation of 64 tokens. Results below are llama-bench averages with its reported variation. The model sizes are from llama-bench and are in GiB.

## Results

| Quant variable | llama-bench quant label | Model size | `pp512` (tok/s) | `tg64` (tok/s) | Status |
|---|---|---:|---:|---:|---|
| `MODEL_IQ3` | IQ3_XXS, 3.0625 bpw | 13.58 GiB | 20.61 +/- 0.29 | 10.44 +/- 1.37 | Complete |
| `MODEL_Q2` | Q2_K - Medium | 12.67 GiB | 13.74 +/- 3.33 | 9.63 +/- 0.57 | Complete |
| `MODEL_Q3` | Q3_K - Medium | 17.27 GiB | 11.00 +/- 5.22 | 0.30 +/- 0.02 | Complete; initial run |
| `MODEL_Q3` | Q3_K - Medium | 17.27 GiB | 8.84 +/- 2.05 | 0.26 +/- 0.02 | Complete; diagnostic repeat |
| `MODEL_Q4` | Q4_K - Medium | 23.38 GiB | 5.56 +/- 0.35 | Not recorded | Initial run; interrupted with Ctrl+C during `tg64` |
| `MODEL_Q4` | Q4_K - Medium | 23.38 GiB | 2.95 +/- 0.24 | 0.04 +/- 0.01 | Complete; repeat added 2026-12-22 |

### Interpretation and caveats

- IQ3 and Q2 had similar decode speeds in these runs; IQ3 was faster in both prefill and decode.
- Q3's decode result was extremely low on both runs. This is not enough to conclude that Q3 quantization itself causes the slowdown: the memory and I/O samples below show substantial system pressure during benchmarking.
- The Q4 repeat completed both tests, but its results were very slow. Its `pp512` result also differed substantially from the earlier run (2.95 vs 5.56 tok/s) despite the same reported command and build. Treat these as run-specific measurements, not a stable estimate of Q4 performance.
- The vmstat captures below were collected during Q3 diagnostics, not the Q4 repeat, so they do not establish the cause of the Q4 results.
- These are measurements at `--n-cpu-moe 34`, not optimized results for each quant. Offload tuning is a separate experiment.
- A 50-chunk perplexity/KL comparison was completed against Q4 reference logits. Results and a base-PPL discrepancy are recorded below.

## 50-chunk quality comparison

The comparison used `results/q4-50.kld` as the Q4 base, `--chunks 50`, `n_ctx=512`, `batch_size=2048`, and `n_seq=4`. The standalone Q4 reference run reported `PPL = 88.7170 +/- 4.27758`; the candidate KL runs each reported `Mean PPL(base) = 72.823796 +/- 3.086369`. This discrepancy should be reconciled before interpreting PPL ratios against the base.

| Quant | Mean PPL (reported +/-) | Mean KL divergence vs Q4 (reported +/-) | RMS `Δp` (%) | Same top probability (%) | `tg64` (tok/s) |
|---|---:|---:|---:|---:|
| IQ3_XXS | 64.4483 +/- 2.7401 | 0.9781 +/- 0.0193 | 16.648 +/- 0.263 | 66.643 +/- 0.418 | 10.44 +/- 1.37 |
| Q2_K | 42.1023 +/- 1.5368 | 0.9129 +/- 0.0157 | 17.267 +/- 0.257 | 65.420 +/- 0.421 | 9.63 +/- 0.57 |
| Q3_K | 43.2112 +/- 1.6104 | 0.5934 +/- 0.0129 | 13.032 +/- 0.251 | 73.553 +/- 0.391 | 0.26 +/- 0.02 (repeat) |

Q2_K remains the **provisional carry-forward candidate**: it had the lowest candidate PPL, and its decode rate (9.63 tok/s) is close to IQ3_XXS (10.44 tok/s). Q3_K had the lowest KL divergence and highest top-probability agreement with Q4, but its measured decode rate was only 0.26 tok/s. The reported PPL(base) mismatch means the PPL-to-base ratios should not drive a final decision until reconciled; repeat quality and speed measurements under controlled conditions before finalizing the serving quant.

## GPU memory observations during Q3

Windows `nvidia-smi` showed the following while the Q3 benchmark was running:

| Snapshot | VRAM used / total | GPU utilization | Driver model |
|---|---:|---:|---|
| 20:57:05 | 5875 / 6141 MiB | 10% | WDDM |
| 20:57:38 | 5893 / 6141 MiB | 4% | WDDM |

`nvidia-smi` listed no running processes in these WDDM snapshots. That process listing does not establish that the benchmark was not using VRAM.

## WSL memory and I/O observations

The active `.wslconfig` was reported as `memory=11GB`, `processors=12`, `swap=4GB`, with `autoMemoryReclaim=disabled`. WSL reported about 10 GiB of memory. A separate `free -h` snapshot showed 10 GiB total, 990 MiB used, 9.8 GiB buff/cache, 9.7 GiB available, and 158 MiB swap used.

The following three `vmstat 1 15` captures were provided while diagnosing Q3. The first was explicitly taken while the `pp512` test was still running. The phase for the next two captures was not specified. `vmstat` is system-wide; the `/mnt/d/...` prompt only identifies the monitoring shell's working directory.

### Capture 1

```text
procs -----------memory---------- ---swap-- -----io---- -system-- -------cpu-------
 r  b   swpd   free   buff  cache   si   so    bi    bo   in   cs us sy id wa st gu
 2  0 391404  90192   5368 10451468    1    8  3031   339  686    0  0  1 99  0  0  0
 2  0 391404  94776   5368 10442844    0    0 50932     0  471  143  0  8 92  0  0  0
 1  0 391400 127832   5368 10430356    0    0 84552     0  597  232  2  7 91  0  0  0
 2  0 391400 117232   5368 10428844    0    0 19668     0  392  125  0  6 94  0  0  0
 1  0 391400 105020   5368 10444920    0    0 43900     0  619  129  2 10 89  0  0  0
 1  0 391400  89780   5368 10449536    0    0 40660     0  371  120  1  6 93  0  0  0
 4  0 391400  88940   5368 10441640    0    0 43428     0  533  166  0  8 91  0  0  0
 1  0 391400  81912   5368 10436176    0    0 48468     0  469  134  3  6 92  0  0  0
 3  0 391400 110564   5368 10401692    0    0 75776     0  492  186  3  6 91  0  0  0
 1  0 391400 113072   5364 10429236    0    0 84044     0  664  169  0 11 89  0  0  0
 3  0 391396  81048   5360 10454636    0    0 106932     0  585  196  1  8 91  0  0  0
 1  0 391396  99912   5348 10421064    0    0 79856     0  508  189  3  6 91  0  0  0
 1  0 391396 104720   5348 10416940    0    0 59040     0  459  156  3  6 91  0  0  0
 3  0 391396  93148   5344 10437140    0    0 77992     0  509  188  2  7 91  0  0  0
 1  0 391392 108676   5340 10440188    0    0 109020     0  595  212  3  6 91  0  0  0
```

### Capture 2

```text
procs -----------memory---------- ---swap-- -----io---- -system-- -------cpu-------
 r  b   swpd   free   buff  cache   si   so    bi    bo   in   cs us sy id wa st gu
 1  0 534796  98780   1532 10489984    1    9  3267   339  694    0  0  1 99  0  0  0
 1  0 534796  89000   1532 10499072    0    0 211044     0 19681  432 10 31 58  2  0  0
 6  0 535352 102224   1532 10488452    0  484 152968   484 14319  287 13 24 63  0  0  0
 6  0 535352  90536   1524 10496136    0    0 184680     0 20245  301 11 28 60  0  0  0
 8  0 535700  94956   1524 10495236    0  268 143964   268 15676  258  7 37 56  0  0  0
 9  0 535700  87708   1532 10505748    0    0 15008    12  927  141  2 12 84  2  0  0
 6  0 536240  88228   1532 10508164    0  456 81232   456 6435  366 13 22 65  0  0  0
 1  0 536240  95652   1532 10497028    0    0 199608     0 16650  362 16 24 60  0  0  0
 6  0 536260  92228   1524 10502036    0   20 213248    20 20334  436 19 28 53  0  0  0
 6  0 536260  96580   1524 10499812    0    0 195048     0 16516  421 13 27 60  0  0  0
12  0 536268  90524   1524 10505740    0    0 13900     4 1263   96  0 14 86  0  0  0
11  0 536612  83336   1524 10513552    0  328 16868   328 1037  115  0 14 86  0  0  0
 4  0 543248  98016   1520 10513516    0 5792 121528 5792 12267  249  9 31 60  0  0  0
 6  0 543248  92056   1520 10511632    0    0 152832     0 10384  294 16 19 65  0  0  0
 6  0 543248  88404   1520 10515316    0    0 226352     0 16678  383  7 27 65  0  0  0
```

### Capture 3

```text
procs -----------memory---------- ---swap-- -----io---- -system-- -------cpu-------
 r  b   swpd   free   buff  cache   si   so    bi    bo   in   cs us sy id wa st gu
 7  0 543112  86196   1520 10520568    1    9  3282   339  696    0  0  1 99  0  0  0
 2  0 543692 102108   1520 10502936    0  548 211628  548 20438  342  9 30 61  0  0  0
 8  0 545808  92104   1520 10515272    0 1948 250360 1948 26670  304  9 41 50  0  0  0
 1  0 548404  84456   1520 10525856    0 1600 197476 1600 15221  377 13 28 59  0  0  0
 6  0 548404  89192   1520 10519708    0    0 141960    0 7212  346 18 15 67  0  0  0
 6  0 548404  90532   1520 10518060    0    0 130760    0 6554  249  7 24 69  0  0  0
 1  0 548828  84668   1520 10524156    0  428 176184  428 15283  315 13 25 62  0  0  0
 1  0 548828  99160   1520 10509428    0    0 134320    0 13324  297 12 24 64  0  0  0
 6  0 549428  89096   1520 10520704    0  548 241576  548 27304  336 11 38 51  0  0  0
 6  0 549428  93948   1520 10514356    0    0 128540    0 12657  282 12 25 63  0  0  0
 9  0 549628  88580   1520 10521260    0  204 109820  204 11455  155  4 33 63  0  0  0
 8  0 549628  91584   1520 10518184    0    0 10596    0 1013  105  0 11 89  0  0  0
 7  0 549844  87516   1520 10521072    0  216  9844  216  967  113  1 14 86  0  0  0
20  0 550196  87796   1520 10522396    0  356  8416  356  787  134  0 14 86  0  0  0
 7  0 551200  87600   1520 10520148    0 1016 122436 1016 12865  265  8 39 52  0  0  0
```

These samples show low free memory, large file cache, heavy block input, and intermittent swap-out (`so`). They are consistent with memory/I/O pressure during the benchmark, but do not by themselves prove which reads belong to the model or identify a single bottleneck.

## Day 3 status and next steps

- Speed results are recorded for Q2, IQ3, Q3, and Q4. The first Q4 decode run was interrupted; a later Q4 repeat completed with `tg64 = 0.04 +/- 0.01 tok/s`.
- Q3 and Q4 results are unexpectedly low and should be rechecked under controlled memory conditions before attributing the slowdown to quantization.
- A 50-chunk PPL/KL comparison is recorded above. Reconcile the standalone-Q4 vs comparison-run base PPL discrepancy and repeat under controlled conditions before finalizing; Q2_K is the provisional Day 4 candidate.
- Next experiment: tune CPU MoE offload and thread count, starting with Q2_K. Revisit Q3/Q4 only with the memory-pressure observations recorded.
