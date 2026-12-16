# inference-lab
**Inference Engineering Lab: Day 0-10** — locally hosting Flint v1.1 (39.8B MoE, ~2.5B active) on an HP Victus i5-13420H + RTX 4050 6GB under WSL2, with a full load-test campaign and report.

---

## 0. Why this project
- **Flint v1.1** (UnsLoth): 39.8B total, ~2.5B active MoE experts (256 total, 6 active + 1 shared per token). Chosen over Qwen4-35B-A3B because it fits the 6 GB VRAM budget with aggressive quantization, and its MoE architecture is a clean study subject.
- This is **serving config tuning**, not model training.
- All benchmarks run under WSL2 Ubuntu on a single laptop (no multi-GPU, no cluster).

---

## 1. Hardware context
| Component | Spec |
|-----------|------|
| GPU | NVIDIA RTX 4050 Laptop, 6 GB VRAM, 192 GB/s bandwidth, compute cap 8.9 |
| CPU | i5-13420H: 4 P-cores + 4 E-cores = 12 threads (2 threads per core) |
| RAM | 16 GB DDR4-3200 dual-channel (theoretical 51.2 GB/s, measured plateau ~40.9 GB/s) |
| Environment | WSL2 Ubuntu, llama.cpp built with CUDA toolkit, networkingMode=mirrored |
| VRAM budget | ~6 GB total; ~5 GB for weights (rested streamed from system RAM via `‑ngl 99`), ~230 MB KV cache (4K ctx), ~717 MB CUDA overhead, ~1 GB CPU‑mapped MoE experts |

---

## 2. Quick start (one‑time setup)

```bash
# 1. Install WSL2 + CUDA (Windows side)
#   - Install latest NVIDIA Windows driver
#   - `wsl --install -d Ubuntu` then `wsl --update`
#   - Edit %UserProfile%\.wslconfig (see below)
#   - `wsl --shutdown` and reopen Ubuntu

# 2. Configure WSL2 (.wslconfig)
#   ```ini
#   [wsl2]
#   networkingMode=mirrored
#   dnsTunneling=true
#   memory=11GB
#   processors=12
#   swap=4GB
#   [experimental]
#   autoMemoryReclaim=disabled
#   ```

# 3. Install in WSL (Ubuntu)
cd ~ && mkdir -p inference-lab && \
  cp -r /mnt/d/<path-to-unzipped>/inference-lab ~/inference-lab && cd ~/inference-lab

# 4. CUDA toolkit (one-time)
cd /tmp && wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb \
  && sudo dpkg -i cuda-keyring_1.1-1_all.deb \
  && sudo apt-get update && sudo apt-get install -y cuda-toolkit \
  && echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc && source ~/.bashrc \
  && nvcc --version

# 5. Setup & download model
cd ~/inference-lab
bash scripts/00_setup.sh                # deps, venv, llama.cpp with CUDA (arch 89)
QUANTS="UD-IQ3_XXS" bash scripts/01_download.sh  # 14.6 GB first quant; add Q2/Q3/Q4 later
source scripts/env.sh && source .venv/bin/activate
llama-server --version
bash scripts/preflight.sh              # should PASS all checks

# 6. Record environment
#    - driver version, nvidia-smi output, llama.cpp commit, .wslconfig, CPU model, RAM type
#    - save to results/environment.md
```

**Every session:**
1. Plugged in; quit Docker, browsers, Teams; Task Manager under ~4 GB RAM used.
2. `cd ~/inference-lab && source scripts/env.sh && source .venv/bin/activate && bash scripts/preflight.sh`
3. After `git pull` of llama.cpp: rebuild and record new commit hash.

**Done when:** `llama-bench --help` runs, preflight passes, and the IQ3_XXS GGUF is in `models/flint/`.

---

## 3. Day-by-day mental model

### Day 1 — Prefill vs Decode (the golden formula)
- **Decode is memory-bound**: `tok/s ≈ memory_bandwidth / bytes_per_token`
- **Prefill is compute-bound**: parallel matrix-matrix over the whole prompt → throughput constant regardless of seq_len
- **Key insight**: doubling prompt length → TTFT doubles, but decode tok/s stays the same
- **Roofline**: measured 55 tok/s decode on IQ3_XXS → 78% of theoretical ceiling (~71 tok/s); missing 22% = kernel overhead, KV reads, clock throttling

### Day 2 — Model anatomy + first Flint run
- GGUF = metadata + tensors (experts, attention, embeddings, router, shared expert)
- `gguf_summary.py` breaks down bytes by bucket; `kv_calc.py` predicts KV cache size
- VRAM accounting: ~5.1 GB weights on GPU (streamed), ~230 MB KV (4K ctx), ~717 MB CUDA overhead, ~1 GB CPU‑mapped experts
- MoE: 256 experts total, 6 active + 1 shared per token; routed experts CPU‑mapped, others streamed on-demand

### Day 3 — Quantization lab (the quant ladder)
| Rung | Size on disk | Active bytes/token | Fits in 6 GB VRAM? |
|------|-------------|--------------------|---------------------|
| UD‑IQ3_XXS | 14.6 GB | ~1 GB | **Yes** (weights streamed, ~5 GB resident) |
| UD‑Q3_K_XL | 18.5 GB | ~1 GB | Spills ~3-4 GB to RAM |
| UD‑Q4_K_XL | 25.1 GB | ~1.3 GB | Spills ~10 GB; too much for sustained use |
| UD‑Q2_K_XL | 13.6 GB | ~1 GB | Fits comfortably |

- Measure speed with `llama-bench`; measure quality with `llama-perplexity` + KL-divergence.
- **Serving quant**: UD‑IQ3_XXS (best speed/quality/fit trade-off).

### Day 4 — MoE offload and threads
- `‑ngl 99 --n-cpu-moe N`: attention, router, shared expert + KV on GPU; first N MoE layers' routed experts on CPU.
- Choose N by: `experts_per_layer_GB / 47` → free VRAM for experts ≈ `6 GB - KV - compute - Windows`.
- Thread sweep: `bench/sweep.py bench/grids/offload.json` → chart decode tok/s vs N per thread count.
- **Winning config**: balance N low enough to keep experts in fast VRAM, high enough to avoid spills.

### Day 5 — KV cache and attention
- KV cache formula: `2 × layers × kv_heads × head_dim × bytes × tokens`
- **GQA**: 4 KV heads vs 32 query heads → 8× smaller cache
- **SWA** (sliding-window awareness): 35/49 Flint layers only keep last 513 tokens → KV much smaller
- **Flash attention**: required for quantized V cache; less memory traffic
- **Do**: `bench/sweep.py bench/grids/kvcache.json`; compare buffer sizes in server logs; rerun perplexity with `-ctk q8_0 -ctv q8_0`

### Day 6 — Batching, slots, prefix caching
- `-b` (logical batch) / `-ub` (physical micro-batch): larger batches improve prefill throughput
- **Continuous batching**: new requests join at next decode step; `--parallel N` creates N slots, splits context among them
- **Prefix caching**: `--shared-prefix-tokens` skips prefill for prompts sharing a prefix
- **Do**: batching grid (`bench/sweep.py bench/grids/batching.json`); load test with `--parallel`, `--levels`, `--requests`; prefix-on vs prefix-off load tests

### Day 7 — Speculative decoding
- Draft proposes k tokens; big model verifies in one forward pass (free because decode is memory-bound)
- Flint v1.1: no native MTP/draft heads (per HF page). Use dense pair (e.g., Qwen3.5-4B target + smaller draft) if experimenting.
- Measure: acceptance rate, tok/s, speed-up; n-gram/lookup drafting on repetitive tasks (code)

### Day 8 — Produce the server + observability
- Finalize `configs/tuned.env` (model rung, `N_CPU_MOE`, threads, `CTX`, `PARALLEL`, KV types, FA, batch sizes)
- OpenAI‑compatible serving:
  ```bash
  scripts/serve.sh configs/tuned.env
  curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"flint","messages":[{"role":"user","content":"Write a Python function that merges overlapping intervals."}],"max_tokens":512}'
  ```
- Point Pi (coding agent) at it via `~/.pi/agent/models.json`
- Observability: `curl localhost:8080/metrics`, `watch -n1 nvidia-smi`, `htop`
- 20‑minute soak: `loadtest.py --levels 2 --requests 40` watching VRAM growth, thermal throttling, errors

### Day 9 — The load‑test campaign
**Method (write before you start):**
- Same machine state every run: plugged in, Windows under ~4 GB RAM, Docker/browsers closed, WSL restarted, cool start, 3 repetitions per cell, report medians + variance.
- Two configs: `baseline.env` vs `tuned.env` (restart server with each).
- Metrics: TTFT, ITL, per-stream decode tok/s, aggregate throughput, p50/p95/p99, error rate. Define goodput SLO up front, e.g. "TTFT p95 < 5 s and per-stream decode > 8 tok/s".

**Do (per config):**
```bash
# Closed loop: capacity vs concurrency, varied prompt lengths
python loadtest/loadtest.py --label baseline --levels 1,2,4,8 --requests 24 \
      --prompt-tokens 128,512,2048 --gen-tokens 128
python loadtest/loadtest.py --label tuned    --levels 1,2,4,8 --requests 24 \
      --prompt-tokens 128,512,2048 --gen-tokens 128

# Open loop: find saturation knee
python loadtest/loadtest.py --label tuned-open --mode open --levels 0.05,0.1,0.2,0.4 --duration 180 \
      --prompt-tokens 512 --gen-tokens 128

# Prefix caching on agent-like workload
python loadtest/loadtest.py --label tuned-prefix --levels 1,4 --requests 24 \
      --shared-prefix-tokens 2048 --prompt-tokens 256 --cache-prompt
```

**What to look for:** where aggregate tok/s stops growing (saturation), where TTFT p95 turns upward (queueing/Little's law), where errors/timeouts appear, how p99 diverges from p50.

**Deliverable:** raw JSONs in `results/`, one table per experiment, goodput number per config.

### Day 10 — Report and publish
```bash
python loadtest/report.py results/loadtest_baseline_*.json results/loadtest_tuned_*.json --out report/
```

**Write-up structure:**
1. **Setup**: hardware, WSL2 limits, llama.cpp commit, driver, model + quant + SHA256 (`sha256sum models/flint/*.gguf`).
2. **Method**: Day 9 method, verbatim.
3. **Results**: baseline vs tuned (throughput, TTFT, ITL, goodput), Day 3‑7 ablations as "what each knob bought" table (offload, threads, FA, KV quant, batching, prefix cache, speculation).
4. **Analysis**: tie every result to the roofline (bandwidth‑bound decode, compute‑bound prefill, MoE expert reads under batching).
5. **Threats to validity**: single machine, thermal behavior, synthetic filler prompts, fixed-length outputs via `ignore_eos`, WSL2 overhead, one model.
6. **Reproduce**: repo with `configs/`, scripts, raw JSON/CSV, exact commands.

**Publish:** GitHub repo + a post (README or blog). Lead with: "what does it take to serve a 40B MoE on a 6 GB laptop GPU?" and the headline numbers.

---

## 4. Key folders and files

```
inference-lab/
  GUIDE.md                # detailed day-by-day guide (the source of truth)
  configs/                baseline.env  tuned.env        # server profiles
  scripts/                env.sh preflight.sh 00_setup.sh 01_download.sh serve.sh wslconfig.recommended
  bench/                  client.py membw.py roofline.py kv_calc.py gguf_summary.py sweep.py grids/*.json
  loadtest/               loadtest.py report.py
  results/                # everything you measure goes here
    day1.md  day2.md  day3.md ...  offload.csv  kvcache.csv  batching.csv  ...
    environment.md  environment measurements
    loadtest_*.json  loadtest raw data
    report/               Day 10 report output
  models/                 # GGUF files (flint/*.gguf)
```

---

## 5. Troubleshooting quick reference
| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| Server dies at load / CUDA OOM | Model spilling out of 6 GB VRAM | Raise `--n-cpu-moe`, lower `-c`, lower `-ub`, or use `-ctk q8_0 -ctv q8_0` |
| Painfully slow, disk light blinking | Model spilling out of RAM (`bi` column in `vmstat`) | Close Windows apps, raise `memory=` in `.wslconfig`, or drop a quant rung |
| Numbers jump between runs | Laptop thermals / power mode | Plug in, set "Best performance", let it cool, repeat 3× |
| `-fa` / `--n-cpu-moe` / `-ctv` rejected | Flag syntax changed in llama.cpp version | Check `--help`; older builds take `-fa` with no value |
| Model won't load, unknown architecture | Need recent llama.cpp build | `git pull` and rebuild (`cmake --build build -j"$(nproc)"`) |
| `localhost:8080` unreachable from Windows | WSL2 networking | Use `networkingMode=mirrored`; `wsl --shutdown` and retry; check Hyper-V firewall |

---

## 6. Concept self‑test (answer each in two sentences)
1. **Prefill vs decode bottlenecks**: Prefill is compute‑bound (parallel matrix multiply, throughput constant regardless of prompt length); decode is memory‑bound (read all active weights per token, throughput limited by VRAM bandwidth).
2. **Why batching raises throughput**: Weights are read once and shared across many concurrent sequences; the GPU amortizes the weight‑fetch cost over more tokens.
3. **MoE active vs total params and offload**: Total = 256 experts per layer; only 6 routed + 1 shared fire per token. `‑ngl 99 --n-cpu-moe N` keeps the first N layers' routed experts on CPU and streams them on‑demand, freeing VRAM for attention/KV.
4. **KV cache formula and GQA/SWA**: `KV ≈ 2 × layers × kv_heads × head_dim × bytes × tokens`. GQA (4 vs 32 KV heads) shrinks it 8×. SWA (35/49 sliding‑window layers) reduces scaling to only the 14 full‑attention layers.
5. **Quantization costs and measurement**: Each rung trades bits/weight for active bytes/token. Measure speed with `llama-bench`; measure quality with `llama-perplexity` + KL-divergence against a reference rung.
6. **Speculative decoding free lunch**: Because decode is memory‑bound, verifying k draft tokens costs ≈ the same as generating 1; speed‑up = 1 / (1 - acceptance_rate). Hurts when draft is slow or acceptance is low.
7. **TTFT vs ITL vs goodput**: TTFT = time for first token (queueing + prefill); ITL = inter‑token latency (decode only); goodput = successful tokens/sec meeting an SLO (e.g., TTFT p95 < 5 s and per‑stream decode > 8 tok/s).
8. **Open vs closed loop**: Closed loop users back off when overwhelmed, hiding overload; open loop exposes saturation (throughput peaks, TTFT p95 rises, errors appear).
9. **Why tensor parallelism exists**: Splits model across GPUs to increase VRAM budget and parallelize compute; not testable here (single GPU laptop).
10. **vLLM/SGLang/TensorRT-LLM vs llama.cpp**: vLLM uses PagedAttention (fragmentation‑free sharing); SGLang has its own scheduler and Python interop; TensorRT-LLM is compiled CUDA. All aim to solve KV cache management and batching differently from llama.cpp's simple slot model.

---
*This project was built by following the GUIDE.md day‑by‑day curriculum, checkpoint measurements, and the full inference‑engineering mental model. See each day's markdown in `results/` and `learnings/` for raw data and reflections.*