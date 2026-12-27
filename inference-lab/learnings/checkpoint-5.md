# Checkpoint 5 — Full Lab Audit, Why Earlier Runs Failed, and Our New Game Plan

**Date:** 2026-12-25  
**Goal Reminder:** Push our laptop (**RTX 4050 6 GB GPU + i5-13420H CPU + 16 GB DDR4 RAM**) to its absolute hardware limits running **Flint v1.1 (39.8B MoE)** for terminal reasoning/chat—aiming for **`< 5s` time-to-first-token (TTFT)** and pushing decode speed as close to **`50 tokens/sec`** as physics allows. Focus is 100% on **inference & systems optimization** (no model training/QLoRA), doing a rock-solid **Python + `llama.cpp` baseline first**, followed by a **C++ & Rust optimization leg**.

---

## 1. Where the Lab Stands Today

- **What works great (Days 0–1):** Our WSL2 + CUDA setup and benchmark formulas are solid. When we ran a small 2.7 GiB model (`Qwen3.5-4B`) that fit completely inside the 6 GB GPU on Day 1, it hit **55.3 tok/s** decode (78% of theoretical hardware max) and **0.20s TTFT** with virtually zero variation between runs.
- **What went wrong (Days 2–5 on Flint 39.8B):**
  - Speed collapsed and jumped wildly from run to run (`9.59 tok/s` once, down to `0.59–1.52 tok/s` and **4-to-6-minute wait times per prompt** in Day 5).
  - Day 2 notes and the root `README.md` had unverified placeholder numbers mixed in.
  - Days 6–10 (batching, prefix caching, speculative decoding, terminal server setup, load testing, final report) haven't been run yet—and *couldn't* usefully be run while a single prompt took 5 minutes.
- **Housekeeping done today:** All polluted Days 2–5 runs are now safely archived in [`../results/archive-mmap-baseline/`](../results/archive-mmap-baseline/) as our **"Before"** baseline, and root `README.md` has been cleaned up to reflect reality.

---

## 2. Plain-English Diagnosis: The 4 Bugs That Crippled Flint

When we inspected yesterday's diagnostic logs (`controlled-repeat-20261224-133335`), we found that **neither your GPU nor your CPU was actually the bottleneck—the system was stuck reading the SSD over and over.** Specifically:

### Bug 1: The `mmap` Double-Counting Trap (The Biggest Culprit)
- Even the smallest Flint file (`Q2_K_XL`) is **12.67 GiB** on disk, while WSL2 only has **~9.35 GiB** of free RAM.
- Normally, splitting the model (`~4.6 GiB` in GPU VRAM + `~8.1 GiB` in system RAM) should fit inside `9.35 GiB` of RAM with room to spare!
- **Why it didn't:** By default, `llama-server` uses a feature called `mmap` (memory-mapped files), which asks Linux to treat the entire `12.67 GiB` disk file as RAM cache. When `llama-server` copied `~4 GiB` of weights onto the GPU, Linux *kept those 4 GiB cached in system RAM too*. Now `12.67 GiB` of file pages were fighting over `9.35 GiB` of RAM.
- Every prompt evicted pages needed by the next prompt, forcing WSL2 to read **51.4 GiB from your SSD during just 8 test prompts** while your RTX 4050 GPU sat **asleep in idle power mode (`P8`, 5% utilization) 90% of the time**!
- **The smoking gun in the logs:** Line 5 of every server log literally warned us:  
  `tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance`
- **The Fix:** Always pass **`--load-mode none`**. That loads GPU weights straight to VRAM without wasting Linux RAM, leaving only the `~8 GiB` of CPU weights in RAM—zero disk reads during chat!

### Bug 2: Leaving 2.4 GB of Fast GPU Memory Empty (`N_CPU_MOE=40`)
- Because Day 4's sweep ran while `mmap` was thrashing the disk, the first setting (`--n-cpu-moe 40`) won by luck.
- Putting 40 of 47 expert layers on the CPU only used **3.69 GB of your 6.0 GB GPU VRAM**, wasting **2.4 GB** of fast GPU memory and pushing too much (`~9.7 GiB`) onto slow system RAM.
- **The Fix:** Re-test `--n-cpu-moe` between **34 and 30**, filling ~5.5–5.8 GB of your 6 GB VRAM.

### Bug 3: Windows Silently Spilling "GPU Memory" Back Into Slow RAM (`N <= 29`)
- When Day 4 tested `N=28` and `N=24` (which need *more* than 6 GB VRAM), the server didn't crash with "Out of Memory." Instead, VRAM froze at `5,885 MiB`.
- Why? Windows graphics drivers have a fallback feature ("Shared GPU Memory") that prevents games from crashing by secretly putting overflow GPU data into regular system RAM over the slow PCIe cable. For LLM inference, that destroys speed silently.
- **The Fix:** Turn off **CUDA - Sysmem Fallback Policy** (`Prefer No Sysmem Fallback`) in NVIDIA Control Panel so true GPU overflow fails immediately and honestly.

### Bug 4: Slow "Efficiency Cores" Dragging Down Fast "Performance Cores"
- Your Intel i5-13420H has **4 fast P-cores** (8 threads) and **4 slow E-cores** (4 threads).
- For every single word generated, the CPU threads have to meet up at 30+ checkpoints. If even one piece of work lands on a slow E-core, all the fast P-cores sit waiting for it.
- **The Fix:** Pin the server to use **only the fast P-cores** (`taskset -c 0-7`).

---

## 3. Physics Check: Are `50 tok/s` and `< 5s TTFT` Possible on Flint `Q2_K`?

Every word Flint generates must read **1.50 GB** of active weights (`~1.32 GB` from GPU VRAM at `192 GB/s` + `~0.19 GB` from CPU DDR4 RAM at `40.9 GB/s`). Even with zero overhead, reading those bytes takes `6.9 ms + 4.5 ms = 11.4 ms` per token—meaning **87.5 tok/s is the hard speed-of-light limit** on this laptop.

- **`< 5s` TTFT (Wait time before the answer starts):** **100% achievable.** Once disk thrashing is gone, reading a 500-token prompt from RAM takes **~2–4 seconds**, and in ongoing multi-turn terminal chat (where past messages are cached via `--cache-prompt`), replies will start in **~0.5–1.8 seconds**.
- **`50 tok/s` Decode Speed:**
  - **Today (broken `mmap`):** `~0.9 tok/s`.
  - **After Leg 1 (`--load-mode none` + `N=30..32` + P-cores in standard `llama.cpp`):** Expect a jump to roughly **`18–32 tok/s`** single-user (and `30–45+ tok/s` combined multi-request throughput), plus bursts higher with zero-VRAM n-gram lookup speculation.
  - **Pushing from `~25 tok/s` toward `40–50 tok/s`:** That last stretch requires cutting the 30-layer CPU↔GPU handoff overhead and overlapping CPU+GPU work—which is the exact mission of our **Leg 2 C++ optimization track**.

---

## 4. What We Learned From Research Papers & Open-Source Projects

We surveyed current arXiv papers and GitHub engines for running big MoE models on small GPUs. They fall into two camps:

1. **Camp 1 — "Copy missing experts to the GPU over the PCIe cable"** (*MoE-Infinity*, *Pre-gated MoE*, *ProMoE*, *HOBBIT*, *MoE-Lightning*):
   - *Why it doesn't fit our single-user decode:* Our laptop's PCIe cable (`~15 GB/s`) is **nearly 3× slower** than our CPU's own RAM (`40.9 GB/s`). Copying expert weights over PCIe takes longer than just running them on the CPU!
2. **Camp 2 — "Keep CPU experts in RAM, send tiny data vectors to the CPU"** (**Our camp!**):
   - **Fiddler** (*arXiv:2402.07033*): Proved that sending a tiny `16 KB` token vector to the CPU beats sending `6 MB` of expert weights over PCIe. (`llama.cpp`'s `--n-cpu-moe` uses this exact principle.)
   - **PowerInfer** (*arXiv:2312.12456*): Pins the *most popular* ("hot") experts across *all* layers into GPU VRAM instead of splitting crudely layer-by-layer.
   - **KTransformers** (*SOSP 2025*, GitHub `kvcache-ai/ktransformers`): Runs the **GPU shared expert at the exact same time as the CPU routed experts** instead of waiting for one to finish before starting the other, and uses spin-locked CPU threads to eliminate wake-up lag.
   - **`ik_llama.cpp`** (GitHub `ikawrakow/ik_llama.cpp`): A high-speed C++ fork of `llama.cpp` that gets **1.3×–1.7× faster** MoE speeds by fusing the three expert math steps (`gate + up + down`) inside fast CPU cache and repacking weights for Intel vector instructions (`AVX2` / `AVX-VNNI`).
   - *Important note:* Flint v1.1's architecture is brand-new (added recently to upstream `llama.cpp` in PR #30928), so older forks don't support Flint out of the box. Studying `ik_llama.cpp` and `KTransformers` and bringing their C++ optimizations into upstream `llama.cpp` for Flint gives us an awesome, original Leg 3 engineering challenge.

> **Update (Checkpoint 6 — 2026-12-27):** We expanded this survey with a full Overlap/Distinction and open-issues audit against [`sudoingX/qwen4-35b-mtp`](https://github.com/sudoingX/qwen4-35b-mtp), [`magnitudedev/magnitude`](https://github.com/magnitudedev/magnitude), [`JustVugg/colibri`](https://github.com/JustVugg/colibri), and [`doublewordai/inference-stack`](https://github.com/doublewordai/inference-stack) — see [`checkpoint-6.md`](./checkpoint-6.md) and [`../docs/ecosystem-mapping.md`](../docs/ecosystem-mapping.md). That audit promoted hardware-adaptive 1-click auto-configuration and multi-hardware portability (laptop + Colab/Kaggle) into a dedicated **Leg 2** ahead of the C++/Rust track (**Leg 3**).

---

## 5. Key Engineering & Learning Decisions We Made

1. **No Raw Assembly Needed — Stick to C++ and Rust:**
   - Even the fastest kernels in `llama.cpp` and `ik_llama.cpp` aren't hand-written assembly; they use **C++ SIMD intrinsics** (special C++ functions that trigger your i5-13420H's `AVX2` and `AVX-VNNI` vector hardware while letting the compiler optimize registers) plus **CUDA C++** on the GPU.
   - Our real bottlenecks are memory traffic and CPU↔GPU coordination, not instruction count. We will only *read* compiler assembly briefly (`perf annotate` / `objdump`) to confirm vector instructions are active, while *writing* **C++** (engine/kernel speedups) and **Rust** (a fast terminal chat UI with live `<think>` blocks and speed/VRAM gauges, plus an async load tester).
2. **"Log-First" Discipline via a Dedicated Python Module (`bench/telemetry.py`):**
   - Never ignore startup logs again. Instead of a separate background "service" (which wastes RAM) or a messy `utils.py` junk-drawer file, we will create a clean, single-purpose Python **module** (`bench/telemetry.py`) imported by both `sweep.py` and `loadtest.py` (and runnable from the command line on any log file).
   - It will automatically:
     1. Pull out every `WARN` / `ERROR` line and check CPU vector flags (`AVX_VNNI`) + exact GPU/CPU/KV memory buffer sizes from `llama-server` logs.
     2. Check Linux disk-read counters (`/proc/vmstat`) before and after every benchmark—automatically marking any run **`CONTAMINATED_PAGING`** if the SSD was touched during generation.
     3. Report **median, min, and max** across repeats instead of hiding wild swings inside a single average.

---

## 6. Exact Checklist When You Resume the Lab

- [ ] **Step 1 (Build the Safety Net):** Create `bench/telemetry.py` (with fail-fast GPU/SIMD/buffer audit, configurable `--ram-reserve-gb` / `--vram-reserve-gb` checks, `/proc/vmstat` zero-paging gate, and greedy CUDA-vs-CPU parity sanity check) and update `client.py`, `sweep.py`, `loadtest.py`, `serve.sh`, and `grids/offload.json` (`--load-mode none`, P-core pinning `taskset -c 0-7`, `N=34..30`).
- [ ] **Step 2 (3-Minute Smoke Test):** Run one single `--load-mode none` test on Flint `Q2_K_XL` at `N=32` on P-cores, read every line of the startup log together, verify zero disk reads (`bi = 0`), and measure our new clean tok/s jump. *(Also test if `IQ3_XXS` fits cleanly without paging at `N=32–33`!)*
- [ ] **Step 3 (Finish Leg 1 — Days 2–10 Cleanly):**
  - Redo Day 2 (exact buffer table), Day 4 (`N=34..30` × P-core threads), and Day 5 (Flash Attention on/off + `f16`/`q8_0`/`q4_0` KV cache up to 16K–32K context).
  - Run Day 6 (micro-batch prefill tuning + `--cache-prompt` prefix caching for `< 2s` chat replies), Day 7 (zero-VRAM n-gram lookup speculation + MTP stability checks on MTP-capable models), Day 8 (terminal server + mid-stream disconnect KV slot check + 20-min thermal soak), Day 9 (closed- & open-loop load tests), and Day 10 (defendable final report).
- [ ] **Step 4 (Leg 2 — Hardware-Adaptive 1-Click Auto-Configurator & Cloud Portability):** Generalize hardware/GGUF profiling across laptops and free-tier Colab/Kaggle GPUs (`llama.cpp` + `vLLM`/`SGLang` behind a clean OpenAI alias gateway) with 1-click local agent export.
- [ ] **Step 5 (Leg 3 — C++ & Rust):** Profile Flint in `llama.cpp` with `perf` + Nsight Systems, implement C++ MoE thread/overlap/fusion optimizations, and build the Rust terminal reasoning chat TUI.
