# Inference Engineering Lab: Day 0-10 (local, zero spend)

**End product:** a roofline-verified, hardware-adaptive open-weight inference stack (starting with a tuned `llama-server` running **Flint v1.1** — 39.8B total, ~2.5B active MoE — on an HP Victus 15: i5-13420H 4P+4E, 16 GB DDR4-3200 dual-channel, RTX 4050 6 GB, NVMe under WSL2, then extending to free-tier Colab/Kaggle GPUs and a 1-click auto-configurator), backed by fail-fast OS/GPU telemetry & parity gates plus a published baseline-vs-tuned load-test report.

> **Reference Ecosystem & Pivot Notes:** See [`docs/ecosystem-mapping.md`](./docs/ecosystem-mapping.md) and [`learnings/checkpoint-6.md`](./learnings/checkpoint-6.md) for how this curriculum maps against [`sudoingX/qwen4-35b-mtp`](https://github.com/sudoingX/qwen4-35b-mtp), [`magnitudedev/magnitude`](https://github.com/magnitudedev/magnitude), [`JustVugg/colibri`](https://github.com/JustVugg/colibri), and [`doublewordai/inference-stack`](https://github.com/doublewordai/inference-stack), including the specific open-issue failure modes our telemetry and parity gates eliminate.

---

## 0. Read this first

### Why Flint v1.1 and not Qwen4-35B-A3B

|                                                                                      | Flint v1.1                                                                                         | Qwen4-35B-A3B                                                             |
| ------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| Real size (from the HF pages)                                                        | 39.8B total, ~2.5B active                                                                          | **~56B total** (name is misleading), ~3B active                     |
| Quants you can use                                                                   | UD-IQ3_XXS 14.6 GB, UD-Q3_K_XL 18.5 GB, UD-Q4_K_XL 25.1 GB                                         | smallest sane Q3 is ~28-30 GB, Q4_K_M 37 GB                               |
| Fit in your real budget (~5 GB VRAM for weights + ~10 GB RAM page cache inside WSL2) | IQ3 just fits, Q3 spills ~3-4 GB, Q4 spills ~10 GB                                                 | everything spills heavily                                                 |
| Architecture trivia worth studying                                                   | 256 experts (6 active + 1 shared), 35 sliding-window layers + 14 full-attention layers, 4 KV heads | hybrid linear/sparse attention, ships MTP layers for speculative decoding |

Flint gives you three honest regimes on one model: **just fits** (IQ3), **spills a little** (Q3), **spills a lot** (Q4). An optional fourth rung, UD-Q2_K_XL (13.6 GB), fits comfortably. That quant ladder is your Day 3 experiment. Qwen4 is optional reading (its MTP speculative decoding is worth understanding, see Day 7).

### Honest expectations (my estimates, to be replaced by your measurements)

- **100 tok/s single-stream on this model is not realistic.** Your RAM is **DDR4-3200 dual-channel** (51.2 GB/s theoretical, roughly 30-40 GB/s real), not DDR5. Back-of-envelope (`bench/roofline.py`) puts the *theoretical* decode ceiling for IQ3_XXS around 45-55 tok/s, and real engines usually reach 20-50% of that, so expect roughly **12-30 tok/s**. The Day 4 sweep tells you the truth.
- **RAM is your real constraint.** Windows was using ~8.6 GB at idle in your spec dump. Whatever you can free before starting WSL is what the model's CPU-side experts get.
- Under concurrency, *aggregate* tok/s can rise well above single-stream. Whether you reach 100 aggregate is a measurable stretch goal, not a promise.
- Everything here is **untested on your hardware**. I ran the Python tooling against a fake server (closed loop, open loop, sweep, report all work), but flag names in llama.cpp change between releases. When a flag is rejected, run `llama-server --help | less` and adapt.
- "Fine-tuning" in this project means **tuning the serving config**, not training the model.

### Concept coverage map

| Core concept                                                                            | Day | Where you touch it                        |
| --------------------------------------------------------------------------------------- | --- | ----------------------------------------- |
| Prefill (compute-bound) vs decode (memory-bound)                                        | 1   | `roofline.py`, `llama-bench` pp vs tg |
| Memory hierarchy and bandwidth, the roofline model                                      | 1   | `membw.py`, `roofline.py`             |
| Model anatomy: weights, embeddings, experts, KV                                         | 2   | `gguf_summary.py`, server startup log   |
| Quantization (bits/weight, imatrix, KLD/perplexity)                                     | 3   | quant ladder + `llama-perplexity`       |
| MoE inference and CPU/GPU expert offload                                                | 4   | `sweep.py` offload grid                 |
| Threads, hybrid P/E cores, NUMA-ish effects                                             | 4   | `-t` sweep                              |
| KV cache sizing, GQA, sliding window, KV quantization                                   | 5   | `kv_calc.py`, kvcache grid              |
| Flash attention                                                                         | 5   | `-fa on/off`                            |
| Batch vs micro-batch, prefill throughput                                                | 6   | batching grid                             |
| Continuous batching, slots, queueing                                                    | 6   | `--parallel`, load test                 |
| Prefix / prompt caching                                                                 | 6   | `--shared-prefix-tokens`                |
| Speculative decoding (draft, MTP, n-gram)                                               | 7   | acceptance rate lab                       |
| Sampling and OpenAI-compatible serving, tool calls                                      | 8   | `/v1/chat/completions`, Pi              |
| Observability (`/metrics`, `/props`, nvidia-smi)                                    | 8   | scraping during load                      |
| TTFT, ITL, throughput, goodput, p95/p99, open vs closed loop, saturation (Little's law) | 9   | `loadtest.py`                           |
| Benchmark methodology, reproducibility, threats to validity                             | 10  | report, `telemetry.py` parity/paging gate |
| Parallelism (tensor/pipeline/expert), gateway routing & cloud engines (vLLM, SGLang)    | 10+ | reading + Colab T4 / Kaggle 2×T4 extension |

### Ecosystem Failure Modes Built Into This Lab's Gates
Real-world open issues across local and cluster inference projects directly inform the verification gates built into Days 2–10 (full audit in [`docs/ecosystem-mapping.md`](./docs/ecosystem-mapping.md)):
- **Opaque VRAM/RAM allocation & hardcoded memory floors** (`magnitudedev/magnitude` `#374`, `#382`, `#388`, `#832`) → solved via deterministic GGUF/KV budgeting + user-configurable RAM/VRAM safety reserves (`--ram-reserve-gb`, `--vram-reserve-gb`).
- **Silent GPU-to-CPU / WDDM / SSD fallbacks** (`JustVugg/colibri` `#2846`, WSL2 `mmap` double-buffering) → solved via `--load-mode none`, disabling CUDA Sysmem fallback, and a fail-fast `/proc/vmstat` zero-paging gate.
- **Silent CUDA precision glitches & KV slot leaks on abort** (`JustVugg/colibri` `#2716` & disconnect hangs) → solved via a greedy CUDA-vs-CPU parity sanity check and a mid-stream client-abort soak test on Day 8.
- **Deep-context OOM & speculative/MTP looping** (`sudoingX/qwen4-35b-mtp` ecosystem) → solved via pre-launch KV+MTP memory accounting and stability-checked `--spec-draft-n-max` sweeps on Day 7.
- **Engine-agnostic routing vs. hidden tuning knobs** (`doublewordai/inference-stack`) → solved via transparent per-hardware profiles (local laptop, Colab T4, Kaggle 2×T4) exposed through a clean OpenAI-compatible alias/gateway interface.

### Folder layout

```
inference-lab/
  GUIDE.md
  configs/   baseline.env  tuned.env        # server profiles
  scripts/   env.sh preflight.sh 00_setup.sh 01_download.sh serve.sh wslconfig.recommended
  bench/     client.py membw.py roofline.py kv_calc.py gguf_summary.py sweep.py grids/*.json
  loadtest/  loadtest.py report.py
  results/                                   # everything you measure goes here
```

---

## Day 0: Environment (WSL2 + CUDA + llama.cpp)

**Windows side**

1. Install the latest NVIDIA Windows driver (it provides CUDA to WSL2). Keep the laptop plugged in. Your power plan is already *High performance*, which is right; also set the Windows power-mode slider to **Best performance** (battery mode wrecks every benchmark). Good news from your dump: the RTX 4050 showed **0 MiB used** at idle (the Intel UHD drives the display), so all 6141 MiB are ours.
2. `wsl --install -d Ubuntu`, then `wsl --update`.
3. Edit `%UserProfile%\.wslconfig`. Yours currently has `memory=8GB`, `processors=4` and `autoMemoryReclaim=gradual`; all three hurt this project (8 GB can't hold the model's CPU-side experts, 4 vCPUs hides your cores, and `gradual` hands the page cache, which *is* your model, back to Windows). Use:
   ```ini
   [wsl2]
   networkingMode=mirrored
   dnsTunneling=true
   memory=11GB
   processors=12
   swap=4GB
   [experimental]
   autoMemoryReclaim=disabled
   ```

   (`scripts/wslconfig.recommended` has the same text.) Then `wsl --shutdown` and reopen Ubuntu. That leaves ~4.5 GB for Windows, so **before every benchmark session** quit Docker Desktop, browsers, Teams and launchers, and check Task Manager shows **under ~4 GB used**. If you can't get there, drop `memory=` to 10GB and use a smaller quant.
4. Disk: your WSL disk shows 908 GB free but its real limit is the drive holding the `.vhdx`, which is probably `C:` (122 GB free). The three quants are ~58 GB, so it fits but gets tight. To move it to `D:` (261 GB free): `wsl --manage Ubuntu --move D:\wsl\ubuntu`.

**Ubuntu side (one-time setup)**

1. Put the lab in WSL's home folder, **not** `/mnt/c` or `/mnt/d`: the Windows mounts go through a slow bridge and memory-mapped model loading becomes painful. Then check with `bash scripts/preflight.sh`.
   ```bash
   cp -r /mnt/d/<path-to-unzipped>/inference-lab ~/inference-lab && cd ~/inference-lab
   ```
2. Install the **CUDA toolkit** (toolkit only; the GPU driver comes from Windows, never install a Linux driver):
   ```bash
   cd /tmp
   wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
   sudo dpkg -i cuda-keyring_1.1-1_all.deb
   sudo apt-get update && sudo apt-get install -y cuda-toolkit
   echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc && source ~/.bashrc
   nvcc --version
   ```

   If the `wget` 404s, use NVIDIA's CUDA downloads selector: Linux, x86_64, WSL-Ubuntu, 2.0, deb (network).
3. Build everything and fetch the first model:
   ```bash
   cd ~/inference-lab
   bash scripts/00_setup.sh                              # deps, venv, builds llama.cpp with CUDA (arch 89), ~10-20 min
   QUANTS="UD-IQ3_XXS" bash scripts/01_download.sh       # 14.6 GB first; other rungs on Day 3 (`INCLUDE_Q2=1` adds Q2)
   source scripts/env.sh && source .venv/bin/activate
   llama-server --version
   bash scripts/preflight.sh                             # everything should now PASS
   ```
4. Record in `results/environment.md`: driver version, `nvidia-smi` output, llama.cpp commit (`logs/llama_cpp_commit.txt`), `.wslconfig`, CPU model, RAM type (DDR4-3200 2x8 GB).

**Done when:** `llama-bench --help` and `llama-server --help` run, preflight passes, and the IQ3_XXS GGUF is in `models/flint/`.

### Every session (not one-time)

Each time you sit down to benchmark or serve:

1. Plugged in; quit Docker Desktop, browsers, Teams; Task Manager under ~4 GB used.
2. Open Ubuntu: `cd ~/inference-lab && source scripts/env.sh && source .venv/bin/activate && bash scripts/preflight.sh`
3. Rebuild only after a `git pull` of llama.cpp: `cd llama.cpp && git pull && cmake --build build -j"$(nproc)"`. Record the new commit hash in your notes, since it can change results.

---

## Day 1: The mental model (prefill vs decode, bandwidth, roofline)

**Learn**

- A transformer forward pass has two phases. **Prefill** processes the whole prompt in parallel: big matrix-matrix multiplies, **compute-bound**. **Decode** generates one token at a time: each token must read *all active weights* from memory, so it is **memory-bandwidth-bound**.
- Therefore `decode tok/s ≈ memory bandwidth / bytes of active weights per token`. This single formula explains most of inference engineering: why quantization speeds things up, why MoE is fast for its size, why batching helps (read the weights once, serve many tokens), why 6 GB of VRAM at 192 GB/s beats 16 GB of RAM at ~50 GB/s.

**Do** (use a small model you already have, e.g. your qwen3.5-4b GGUF, to calibrate your tools)

```bash
python bench/membw.py                      # your RAM bandwidth plateau, GB/s (expect ~30-40 on DDR4-3200 dual channel; peak is 51.2)
llama-bench -m /path/to/qwen3.5-4b.gguf -ngl 99 -p 512 -n 128 -r 3 -fa 1
# pp512 = prefill tok/s, tg128 = decode tok/s
python bench/roofline.py --file-gb <gguf size> --total-params-b 4 --active-params-b 4 \
       --ram-bw <membw plateau> --gpu-share 1.0 --measured <tg128>
```

**Deliverable:** `results/day1.md` with the three numbers and one paragraph: what efficiency (% of ceiling) did you get, and what do you think the missing percentage is (kernel overhead, KV reads, clocks)?

**Check yourself:** Why does doubling prompt length barely change decode speed but hugely change time-to-first-token?

---

## Day 2: Anatomy of the model and your first Flint run

**Learn:** a GGUF is metadata + tensors. In an MoE, per layer you have attention weights, a router, a shared expert and 256 routed experts, of which only 6 fire per token. Token embeddings are a lookup table, so a large embedding is *storage* cost, not *bandwidth* cost.

**Do**

```bash
python bench/gguf_summary.py "$MODEL_IQ3"       # bytes by bucket: experts vs attention vs embeddings
python bench/kv_calc.py --ctx 4096,16384,262144 # predicted KV cache sizes (SWA-aware vs naive)
scripts/serve.sh configs/baseline.env           # first load; watch the startup log
```

In the startup log find and copy into your notes: how many layers were offloaded, the `CPU_Mapped model buffer size`, the `CUDA0 model buffer size`, the **KV buffer sizes**, and the load time. Then:

```bash
curl -s localhost:8080/health
curl -s localhost:8080/props | head -c 600
curl -s localhost:8080/completion -d '{"prompt":"Write a haiku about caches.","n_predict":64}' | head -c 600
```

**VRAM budget to plan with:** 6141 MiB total, minus ~0.5-0.8 GB for CUDA context, compute buffers and KV, leaves ~5 GB for weights. PCIe is Gen4 x8 (~16 GB/s each way): fine for decode, but it is the ceiling whenever llama.cpp copies CPU-resident weights to the GPU to speed up big prefill batches (relevant on Day 6).

**Deliverable:** a memory-accounting table in `results/day2.md`: predicted (from `gguf_summary` + `kv_calc`) vs actual (from the log) for VRAM, RAM, KV. Explain every gap.

**Check yourself:** The IQ3 file is ~14.6 GB but active weights per token are ~1 GB. Why isn't decode speed set by 14.6 GB?

---

## Day 3: Quantization lab (the quant ladder)

**Learn:** bits-per-weight, why K-quants/I-quants exist, what an importance matrix does, why Unsloth's "UD" quants keep sensitive tensors at higher precision, and how to *measure* damage instead of guessing: **perplexity** and **KL divergence** against a reference.

**Do**

1. Speed for each rung with the same flags (edit `MODEL` or use `-m`):
   ```bash
   for m in ${MODEL_Q2:+"$MODEL_Q2"} "$MODEL_IQ3" "$MODEL_Q3" "$MODEL_Q4"; do   # Q2 only if downloaded
     llama-bench -m "$m" -ngl 99 --n-cpu-moe 34 -fa 1 -p 512 -n 64 -r 2
   done
   ```

   If `llama-bench` rejects `--n-cpu-moe`, check `llama-bench --help` for its spelling.
2. Watch the spill cases (Q3 spills a little, Q4 a lot, given your ~10 GB page-cache budget): run the Q3 and Q4 benches with `vmstat 1` running in a second terminal. The `bi` column (blocks read from disk) jumping while tg collapses is the page cache failing to hold the model.
3. Quality: fetch wikitext (`cd ~/inference-lab/llama.cpp && ./scripts/get-wikitext-2.sh`), then
   ```bash
   # reference logits from the biggest rung (slow, run once)
   llama-perplexity -m "$MODEL_Q4" -f wikitext-2-raw/wiki.test.raw --chunks 50 -ngl 99 --n-cpu-moe 34 \
       --kl-divergence-base results/q4.kld
   # compare the smaller rungs against it
   llama-perplexity -m "$MODEL_IQ3" -f wikitext-2-raw/wiki.test.raw --chunks 50 -ngl 99 --n-cpu-moe 34 \
       --kl-divergence-base results/q4.kld --kl-divergence
   ```

**Deliverable:** table `quant | GB | bits/weight | pp tok/s | tg tok/s | mean KLD | perplexity`. Conclude which rung is your *serving* quant and why. (The IQ3_XXS vs Q3_K_XL question is exactly the speed-vs-quality-vs-fit trade-off, and your WSL memory cap is part of it.)

**Check yourself:** Why can a *larger* quant be only slightly slower in an MoE but dramatically slower once it no longer fits in RAM?

---

## Day 4: MoE offload and threads (the biggest lever)

**Learn:** with `-ngl 99 --n-cpu-moe N`, attention, router, shared experts and the KV cache sit on the GPU, while the routed experts of the first N MoE layers stay on the CPU. Lower N pushes more experts into the 6 GB of VRAM (faster) until you run out of VRAM (crash or slowdown). Your i5-13420H is **4 P-cores (8 threads) + 4 E-cores = 12 threads**. More threads is **not** automatically better: E-cores can drag the slowest thread, and inside WSL2 you can't pin threads to P-cores, so Windows decides. The grid tests 4, 6, 8 and 12 threads.

**Do**

```bash
python bench/sweep.py bench/grids/offload.json --out results/offload.csv
```

This restarts the server for every combo (5 N values x 4 thread counts) and records VRAM, prefill and decode speed. It takes a while; run it when you are not using the machine. Open the CSV in a spreadsheet, or `python -c "import pandas"` if you prefer.

Sizing rule of thumb to choose the N range: `experts per layer ≈ (routed-expert GB from gguf_summary) / 47`. Free VRAM for experts ≈ `6 GB - Windows/display use - KV - compute buffers`.

**Deliverable:** a chart of decode tok/s vs N (one line per thread count) and your winning `(N, threads)`. Update `configs/tuned.env`. Feed the real GPU share back into `roofline.py` and compare ceiling vs measured.

**Check yourself:** Why does decode speed stop improving, or fall, when N gets too low?

---

## Day 5: KV cache and attention

**Learn**

- KV cache grows with context and with number of concurrent sequences: `2 × layers × kv_heads × head_dim × bytes × tokens`. **GQA** (4 KV heads vs 32 query heads) shrinks it 8x. **Sliding-window layers** (35 of Flint's 49) only need the last 513 tokens, so only the 14 full-attention layers scale with context (`kv_calc.py` shows 7 GB at 262k f16 vs 24.5 GB naive).
- **Flash attention** computes attention in tiles without materializing the full score matrix: less memory traffic, and it is required for a quantized V cache.
- vLLM's PagedAttention and llama.cpp's slot cache solve the same problem (fragmentation, sharing) differently; read about both.

**Do**

```bash
python bench/sweep.py bench/grids/kvcache.json --out results/kvcache.csv   # 27 combos, run overnight
```

Edit the grid's `--n-cpu-moe` to your Day 4 winner first. Compare the KV buffer size in each server log against `kv_calc.py`; if llama.cpp allocates more than the SWA-aware number, look for `--swa-full` in `--help` and learn what it trades.
Quality check for KV quantization: rerun the Day 3 perplexity command with `-ctk q8_0 -ctv q8_0` and `-ctk q4_0 -ctv q4_0`.

**Deliverable:** a table of max usable context vs KV type that fits your VRAM, plus the perplexity cost of each. Update `tuned.env` (`CTX`, `CTK`, `CTV`, `FA`).

**Check yourself:** If you double `--parallel`, what exactly doubles?

---

## Day 6: Batching, slots and prefix caching

**Learn**

- `-b` (logical batch) and `-ub` (physical micro-batch) control how prompt tokens are chunked in prefill; bigger micro-batches improve GPU utilization but cost memory.
- **Continuous batching:** the server runs one decode step across all active sequences, and new requests join at the next step instead of waiting for a batch to finish. `--parallel N` creates N slots and splits `-c` among them (`-c 16384 --parallel 4` = 4096 tokens each).
- **Prefix caching:** if a request's prompt starts with tokens already in a slot's cache, that prefill work is skipped.
- For MoE, batching is **less free** than for dense models: different tokens route to different experts, so a batch reads more distinct expert weights. The load test will show how much.

**Do**

```bash
python bench/sweep.py bench/grids/batching.json --out results/batching.csv     # prefill-heavy probe
scripts/serve.sh configs/tuned.env                                             # terminal 1
python loadtest/loadtest.py --label slots4 --levels 1,2,4 --requests 12 \
       --prompt-tokens 512 --gen-tokens 128                                    # terminal 2
python loadtest/loadtest.py --label prefix-off --levels 1,4 --requests 12 --shared-prefix-tokens 1024
python loadtest/loadtest.py --label prefix-on  --levels 1,4 --requests 12 --shared-prefix-tokens 1024 --cache-prompt
```

**Deliverable:** best `(-b, -ub)` for prefill; aggregate tok/s vs concurrency curve; TTFT with and without prefix caching.

**Check yourself:** Why does TTFT, not decode speed, blow up first when concurrency exceeds the number of slots?

---

## Day 7: Speculative decoding

**Learn:** a cheap *draft* proposes k tokens, the big model verifies them in **one** forward pass, and accepted tokens are free. It works because decode is memory-bound: verifying k tokens costs about the same weight reads as generating one. Speed-up depends on the **acceptance rate** and the draft's own cost. Variants: separate draft model, **MTP** heads built into the model, n-gram/lookup drafting (great for code and repetitive text). For MoE targets, verification touches more experts, which eats into the gain.

**Do**

1. `llama-server --help | grep -i -B1 -A2 spec` to see what your build supports (see [`sudoingX/qwen4-35b-mtp`](https://github.com/sudoingX/qwen4-35b-mtp) for `--spec-type draft-mtp --spec-draft-n-max 2` on Qwen4-35B-A3B; Flint v1.1 ships no MTP head or draft model).
2. Run the lab on a **dense pair you already have**: a larger target plus a smaller same-family draft (for example a qwen3.5 family pair). Use the flags your `--help` shows (typically `-md draft.gguf`, draft max/min tokens). Measure tok/s with and without drafting across three task types: code, chat, summarization.
3. Try n-gram/lookup-style speculation on Flint if your build exposes it, on a repetitive-output task (code refactor). When testing MTP-capable models (locally or on Colab/Kaggle), sweep `--spec-draft-n-max` (e.g., `1, 2, 3`) and verify **both** net tok/s speedup and behavioral stability (no repetitive tool-call loops).
4. Record the acceptance rate from the server log or the `timings` fields.

**Deliverable:** table `task | draft | tok/s | speed-up | acceptance`, plus a paragraph on when it hurts.

**Check yourself:** Why does a high acceptance rate with a slow draft model still lose?

---

## Day 8: Assemble the server and make it observable

**Do**

1. Finalize `configs/tuned.env` from Days 3-7 (model rung, `N_CPU_MOE`, threads, `CTX`, `PARALLEL`, KV types, FA, batch sizes). Keep a one-line changelog in the file: *what changed, which measurement justified it*.
2. Serve and verify OpenAI compatibility:
   ```bash
   scripts/serve.sh configs/tuned.env
   curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
     "model":"flint","messages":[{"role":"user","content":"Write a Python function that merges overlapping intervals."}],
     "max_tokens":512}'
   ```

   Flint is a reasoning model, so responses may include reasoning text; read the model card's sampling recommendations (temperature 1.0, top-p 0.95, top-k 20) and set them client-side.
3. Point a client at it. Pi (from the HF pages), in `~/.pi/agent/models.json`:
   ```json
   { "providers": { "llama-cpp": {
       "baseUrl": "http://localhost:8080/v1", "api": "openai-completions", "apiKey": "none",
       "models": [ { "id": "flint" } ] } } }
   ```

   Install with `npm install -g @earendil-works/pi-coding-agent`, run `pi` in a project, and give it a small coding task. This is your realistic *agentic* workload: long prompts, tool calls, lots of prefix reuse. Note how it behaves.
4. Observability while it works: `curl -s localhost:8080/metrics | head -40`, `watch -n1 nvidia-smi`, `htop`. Learn which metric is queue depth, which is prefill/decode throughput.
5. **Parity & disconnect sanity check** (addressing silent CUDA corruption and slot-leak issues seen in `JustVugg/colibri`): run a greedy (`temperature=0`) CUDA-vs-CPU token comparison on a short prompt, then intentionally abort several streaming requests mid-generation and confirm KV slots free cleanly without hanging follow-up requests.
6. 20-minute soak: run `loadtest.py --levels 2 --requests 40` and watch for VRAM growth, thermal throttling (`nvidia-smi -q -d PERFORMANCE`), `/proc/vmstat` paging (`bi == 0`), and errors.

**Deliverable:** `docs/serving.md`: how to start, health-check, monitor and stop the server, with the final flags and why each is set.

---

## Day 9: The load-test campaign

**Method (write it down before you start)**

- Same machine state every run: plugged in, Windows under ~4 GB RAM used, Docker Desktop and browsers closed, WSL restarted, `.wslconfig` unchanged, cool start. Warm up first (the harness does). **3 repetitions per cell**; report medians and note variance.
- Two configs: `baseline.env` and `tuned.env` (restart the server with each; `--parallel` is a startup flag).
- Metrics: **TTFT** (queueing + prefill), **ITL** (inter-token latency), per-stream decode tok/s, aggregate throughput, p50/p95/p99, error rate. Define a **goodput** SLO up front, e.g. "TTFT p95 < 5 s and per-stream decode > 8 tok/s", and report the highest load that meets it.

**Do** (for each config, server running):

```bash
# 1. closed loop: capacity vs concurrency, varied prompt lengths
python loadtest/loadtest.py --label baseline --levels 1,2,4,8 --requests 24 \
      --prompt-tokens 128,512,2048 --gen-tokens 128
python loadtest/loadtest.py --label tuned    --levels 1,2,4,8 --requests 24 \
      --prompt-tokens 128,512,2048 --gen-tokens 128
# 2. open loop: find the saturation knee (pick rates around your 1-user capacity)
python loadtest/loadtest.py --label tuned-open --mode open --levels 0.05,0.1,0.2,0.4 --duration 180 \
      --prompt-tokens 512 --gen-tokens 128
# 3. prefix caching on an agent-like workload
python loadtest/loadtest.py --label tuned-prefix --levels 1,4 --requests 24 \
      --shared-prefix-tokens 2048 --prompt-tokens 256 --cache-prompt
```

**What to look for:** where aggregate tok/s stops growing (compute/bandwidth saturation), where TTFT p95 turns upward (queueing begins; Little's law: in-flight = arrival rate x latency), where errors or timeouts appear, and how p99 diverges from p50. Closed loop hides overload (users back off); open loop exposes it.

**Deliverable:** raw JSONs in `results/`, one table per experiment, your goodput number per config.

---

## Day 10: Report and publish

```bash
python loadtest/report.py results/loadtest_baseline_*.json results/loadtest_tuned_*.json --out report/
```

**Structure of the write-up**

1. Setup: hardware, WSL2 limits, llama.cpp commit, driver, model + quant + SHA256 (`sha256sum models/flint/*.gguf`).
2. Method: the Day 9 method, verbatim.
3. Results: baseline vs tuned (throughput, TTFT, ITL, goodput), the Day 3-7 ablations as a "what each knob bought" table (offload, threads, FA, KV quant, batching, prefix cache, speculation).
4. Analysis: tie every result back to the roofline (bandwidth-bound decode, compute-bound prefill, MoE expert reads under batching).
5. Threats to validity: single machine, thermal behavior, synthetic filler prompts (random words, not real text), fixed-length outputs via `ignore_eos`, WSL2 overhead, one model.
6. Reproduce: repo with `configs/`, scripts, raw JSON/CSV, exact commands.

**Publish:** GitHub repo + a post (README or blog). Lead with the question "what does it take to serve a 40B MoE on a 6 GB laptop GPU?" and the headline numbers.

**Concept self-test before you call it done** (you should answer each in two sentences): prefill vs decode bottlenecks; why batching raises throughput; MoE active vs total params and what offload moves where; KV cache formula and what GQA/SWA change; what quantization costs and how you measured it; how speculative decoding gets a free lunch and when it doesn't; TTFT vs ITL vs goodput; open vs closed loop; why tensor parallelism exists (and why you couldn't test it); how vLLM/SGLang/TensorRT-LLM differ from llama.cpp in scheduling and memory management (read their docs; Flint's own repo ships an SGLang kit for 80 GB-class GPUs).

---

## Working with your coding agent (pi.dev)

Give the agent this guide plus these sources, and ask it to verify every flag against `--help` of *your* build before running:

- Flint GGUF page: https://huggingface.co/unsloth/flint-v1.1-GGUF and Unsloth's run guide: https://unsloth.ai/docs/models/flint
- Base model card (architecture, sampling settings): https://huggingface.co/RecursiveSI/flint-v1.1
- Qwen4 GGUF page & MTP reference repo: https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF and https://github.com/sudoingX/qwen4-35b-mtp
- Reference local & cluster inference repos: https://github.com/magnitudedev/magnitude, https://github.com/JustVugg/colibri, https://github.com/doublewordai/inference-stack (mapped in [`docs/ecosystem-mapping.md`](./docs/ecosystem-mapping.md))
- llama.cpp: https://github.com/ggml-org/llama.cpp (the server and `llama-bench` READMEs live under `tools/`; confirm paths in your checkout)
- Unsloth quant methodology: https://unsloth.ai/docs/basics/unsloth-dynamic-v3.0-gguf

Good prompts: "Read `bench/client.py` and `loadtest/loadtest.py`, then add a `/metrics` scraper that records queue depth every second", "Add a `--think-budget` option to the load tester", "Parse `results/offload.csv` and plot decode tok/s vs `--n-cpu-moe` per thread count".

## Troubleshooting

- **Server dies at load / CUDA OOM:** raise `--n-cpu-moe`, lower `-c`, lower `-ub`, or use `-ctk q8_0 -ctv q8_0`. Windows itself uses some VRAM.
- **Painfully slow, disk light blinking:** model is spilling out of RAM. Check `free -h` inside WSL, close Windows apps, raise `memory=` (leave Windows 4 GB), or drop a quant rung. Fallback if WSL2's memory cap is the blocker: a native Windows build of llama.cpp avoids the VM cap entirely.
- **Numbers jump around between runs:** laptop thermals or power mode. Plug in, set Best performance, let it cool, repeat 3 times.
- **`-fa` / `--n-cpu-moe` / `-ctv` rejected:** flag syntax changed in your llama.cpp version; check `--help`. Older builds take `-fa` with no value.
- **Model won't load, unknown architecture:** `git pull` and rebuild llama.cpp (the `flint` architecture needs a recent build).
- **`localhost:8080` unreachable from Windows:** you use `networkingMode=mirrored`, so localhost is shared between Windows and WSL. If it still fails, `wsl --shutdown` and retry, and check the Windows Hyper-V firewall rule for WSL.
