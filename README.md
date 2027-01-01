# inference-lab

**Inference Systems Engineering Lab & Hardware-Adaptive Auto-Configurator** — pushing open-weight sparse MoE models (starting with **Flint v1.1**: 39.8B total, ~2.5B active MoE: 256 routed experts, 6 active + 1 shared per token) to the physics limits of constrained consumer hardware (**Intel i5-13420H + 16 GB DDR4-3200 + NVIDIA RTX 4050 6 GB VRAM** under WSL2) and free-tier cloud GPUs (**Colab T4 / Kaggle 2×T4**), backed by fail-fast OS/GPU telemetry gates, CUDA-vs-CPU parity checks, load testing, a 1-click local AI configurator, and a follow-on **C++ / Rust optimization track**.

> **Ecosystem & Reference Mapping:** See [`inference-lab/docs/ecosystem-mapping.md`](./inference-lab/docs/ecosystem-mapping.md) and [`inference-lab/learnings/checkpoint-6.md`](./inference-lab/learnings/checkpoint-6.md) for a detailed Overlap/Distinction analysis and open-issues audit against [`sudoingX/qwen4-35b-mtp`](https://github.com/sudoingX/qwen4-35b-mtp), [`magnitudedev/magnitude`](https://github.com/magnitudedev/magnitude), [`JustVugg/colibri`](https://github.com/JustVugg/colibri), and [`doublewordai/inference-stack`](https://github.com/doublewordai/inference-stack).

---

## 1. Hardware & Memory Envelope

| Component | Specification | Measured / Practical Limit |
| :--- | :--- | :--- |
| **GPU** | NVIDIA RTX 4050 Laptop (Ada, cc 8.9) | **6,140 MiB VRAM**, **192 GB/s** bandwidth |
| **CPU** | Intel Core i5-13420H (4 P-cores + 4 E-cores = 12 threads) | Supports `AVX2` + `AVX-VNNI` (`vpdpbusd`) |
| **System RAM** | 16 GB DDR4-3200 dual-channel (51.2 GB/s peak) | **40.9 GB/s** measured read plateau (`bench/membw.py`) |
| **PCIe Bus** | PCIe Gen4 x8 | ~14–16 GB/s (slower than DDR4 RAM $\rightarrow$ compute CPU experts in-place, don't stream weights) |
| **WSL2 Budget** | Ubuntu on WSL2 (`memory=11GB`, `autoMemoryReclaim=disabled`) | **~10.0 GiB total** (~9.35 GiB usable for CPU weights) |

---

## 2. Project Roadmap & Current Status

Follow [`inference-lab/GUIDE.md`](./inference-lab/GUIDE.md) for the Day 0–10 curriculum, [`inference-lab/learnings/checkpoint-5.md`](./inference-lab/learnings/checkpoint-5.md) for the mid-lab audit, and [`inference-lab/learnings/checkpoint-6.md`](./inference-lab/learnings/checkpoint-6.md) + [`inference-lab/docs/ecosystem-mapping.md`](./inference-lab/docs/ecosystem-mapping.md) for the ecosystem mapping, open-issues audit, and three-leg engineering plan.

### Leg 1: Verified `llama.cpp` Systems Baseline & Certification Gates (In Progress)
- [x] **Day 0 — Environment Setup:** WSL2, CUDA toolkit (arch 89), `llama.cpp` build `756aea708`, preflight checks passing.
- [x] **Day 1 — Roofline Calibration (`Qwen3.5-4B` `UD-Q4_K_XL`, 2.70 GiB, 100% in VRAM):** Verified **2,899 tok/s** prefill (`0.20 s` TTFT) and **55.29 tok/s** decode (**78%** of `71.1 tok/s` theoretical ceiling) — [`results/day1.md`](./inference-lab/results/day1.md).
- [x] **Mid-Lab Audit & Baseline Archive (Checkpoint 5):** Diagnosed why initial Days 3–5 Flint runs collapsed to `0.59–1.52 tok/s` and `99–364 s` TTFT (`mmap` double-buffering `12.67 GiB` inside `9.35 GiB` WSL2 page cache $\rightarrow$ `51.44 GiB` SSD thrashing, plus under-filled VRAM at `N=40` and silent WDDM shared-memory spillover at `N<=29`). Archived polluted runs under [`results/archive-mmap-baseline/`](./inference-lab/results/archive-mmap-baseline/).
- [x] **Ecosystem & Open-Issues Audit (Checkpoint 6):** Mapped the lab against `qwen4-35b-mtp`, `magnitude`, `colibri`, and `doublewordai/inference-stack`; identified recurring failure modes (silent CPU/Sysmem fallbacks, hardcoded memory floors, VRAM underutilization, CUDA precision glitches, KV slot leaks on abort, and MTP stability trade-offs) to harden directly in our harness.
- [x] **Step 1 — Log, Telemetry & Pre-Launch Fit Gate (`bench/telemetry.py`):** Enforced `--load-mode none`, fail-fast GPU/SIMD startup auditing, configurable `--ram-reserve-gb` / `--vram-reserve-gb` pre-launch GGUF OOM protection (`--check-model`), `/proc/vmstat` zero-paging gate, and median/min/max reporting.
- [x] **Days 2–5 Clean Redo (`--load-mode none` RAM+VRAM Regime):** Reconciled exact GGUF/KV/SWA buffer sizes ([`results/day2.md`](./inference-lab/results/day2.md)); completed clean 4-rung quantization ladder ([`results/day3.md`](./inference-lab/results/day3.md)); tuned `UD-Q2_K_XL` at `N_CPU_MOE=32, -t 8` on P-cores (`0-7`) to **`31.05 tok/s`** decode and **`1.06 s`** 512-tok TTFT ([`results/day4.md`](./inference-lab/results/day4.md)); verified Flash Attention (`-907 MiB` compute buffer at 16K) and KV quantization ceilings (`f16` $\rightarrow$ `16K`, `q8_0` $\rightarrow$ `32K` @ `29.8 tok/s` w/ `89.3%` Top-1 parity, `q4_0` $\rightarrow$ `64K` @ `29.4 tok/s` inside 6 GB VRAM — [`results/day5.md`](./inference-lab/results/day5.md)).
- [x] **Day 6 — Batching, Slots & Prefix Cache:** `-b`/`-ub` sweep picked **`-b 2048 -ub 1024`** (`2.34 s` 2K-tok TTFT / `886 tok/s` prefill vs `3.42 s` at `-ub 512`, `+80 MiB` VRAM, decode unchanged); concurrency curve on `--parallel 4` is only **`1.34×`** aggregate from 1→4 clients (`25.2 → 33.6 tok/s`, per-user `30 → 10.6 tok/s`, MoE batching is "less free"), so **2 clients** is the sweet spot (`31.6 tok/s` aggregate, `19 tok/s` each, `1.4 s` TTFT); prefix caching cut 1-client TTFT `1.91 → 0.90 s` and 4-client p95 TTFT `8.9 → 3.6 s`. Runs carry a strict-gate `CONTAMINATED_PAGING` flag (3–60 MiB reads, zero swap) — see caveat in [`results/day6.md`](./inference-lab/results/day6.md).
- [ ] **Target Serving Profile (add-on after Leg 1 is complete):** **≥ `128K` context, `2` concurrent clients, ~`30 tok/s` decode.** Plan: single-slot `q4_0` KV, `--n-cpu-moe` 32–38 sweep to trade RAM for VRAM, TTFT-at-depth and needle-in-a-haystack checks (Flint's trained context is `262,144`; `1M` is out of scope — ~`8.4 GiB` KV alone). Note `-c` is split across `--parallel` slots, so 2 users at 128K each needs `-c 262144 --parallel 2`.
- [ ] **Days 7–10 — Speculation, Disconnect Soak & Load-Test Campaign:** Test zero-VRAM n-gram lookup speculation (and MTP draft-depth stability on MTP-capable models), verify KV slot reclamation under mid-stream client disconnects, run closed-loop & open-loop Poisson load tests, and publish the final report.

### Leg 2: Hardware-Adaptive 1-Click Auto-Configurator & Multi-Tier Portability (Planned)
- [ ] **Model- & Hardware-Agnostic Profiler:** Generalize `gguf_summary.py`, `kv_calc.py`, `membw.py`, and `roofline.py` to probe any host (Windows/WSL2/Linux laptop, free Colab T4 16 GB, Kaggle 2×T4 32 GB) and inspect any GGUF (including automatic MTP head detection and SWA/GQA KV sizing).
- [ ] **1-Click Verified Local AI Setup & Agent Export:** Auto-generate optimal flags with explicit user-defined RAM/VRAM safety reserves, run a 30-second roofline + zero-paging + parity verification gate, and emit 1-click OpenAI-compatible client configs for local coding agents (Pi, OpenCode, Claude Code, Cursor).
- [ ] **Multi-Engine Cloud Parity (`vLLM` / `SGLang` + Gateway):** Run the same `loadtest.py` suite on Colab/Kaggle GPUs with `vLLM` / `SGLang` (tensor parallelism, PagedAttention/RadixAttention, MTP) behind a lightweight alias-routing gateway inspired by `doublewordai/inference-stack`.

### Leg 3: C++ & Rust Optimization Track (Planned After Leg 1–2)
- [ ] **C++ Engine & Kernel Profiling:** Profile Flint `Q2_K_XL` with `perf` + Nsight Systems (`nsys`); study `ik_llama.cpp` / `KTransformers` / `colibri` techniques (L2-fused `gate+up+down` MoE loops, AVX-VNNI intrinsics verification, spin-barrier P-core affinity, and async CUDA stream overlap between Flint's GPU shared expert and CPU routed experts) to push single-stream decode toward the `40–50 tok/s` physical stretch goal.
- [ ] **Rust Terminal Reasoning Client & Load Tester:** Build a low-overhead terminal chat TUI (`tokio` + `reqwest` + `ratatui`) with collapsible `<think>` blocks and live TTFT/ITL/VRAM/cache-hit telemetry.

---

## 3. Reference Ecosystem Landscape

| Repository | Primary Focus | What We Borrow / Solve Better |
| :--- | :--- | :--- |
| [`sudoingX/qwen4-35b-mtp`](https://github.com/sudoingX/qwen4-35b-mtp) | `llama.cpp` native MTP speculative decoding & context-depth A/B probes | Auto-detect MTP tensors, benchmark draft depths (`--spec-draft-n-max`), and gate against long-context OOM & agentic tool-call loops. |
| [`magnitudedev/magnitude`](https://github.com/magnitudedev/magnitude) | Rust 3-tier (GPU/RAM/SSD) engine & 1-click agent UX | Adopt 1-click hardware probing & agent integration UX while fixing opaque VRAM underutilization (`#374`/`#382`) and hardcoded memory floors (`#388`/`#832`) via deterministic budgets & explicit reserves. |
| [`JustVugg/colibri`](https://github.com/JustVugg/colibri) | Pure-C zero-dep hierarchical MoE streaming (`pread`/`O_DIRECT`/`mmap`) | Apply `O_DIRECT`/no-`mmap` I/O discipline while preventing silent CPU fallbacks (`#2846`), CUDA precision corruption (`#2716`), and mid-stream disconnect KV slot leaks. |
| [`doublewordai/inference-stack`](https://github.com/doublewordai/inference-stack) | Helm + Onwards AI Gateway over `vLLM` / `SGLang` / `TensorRT-LLM` | Adopt engine-agnostic OpenAI alias routing and Prometheus `/metrics` while keeping low-level tuning knobs transparent across laptop and Colab/Kaggle profiles. |

---

## 4. Repository Structure

```text
inference-lab-repo/
  README.md                                    # Project overview, roadmap & ecosystem summary
  inference-lab/
    GUIDE.md                                   # Day 0-10 curriculum guide & multi-tier extension
    docs/
      ecosystem-mapping.md                     # Overlap/Distinction tables & open-issues audit (4 repos)
    configs/
      baseline.env  tuned.env                  # llama-server profiles
    scripts/
      00_setup.sh  01_download.sh  env.sh      # Build, model download & environment setup
      preflight.sh  serve.sh                   # Preflight checks & server launcher
      wslconfig.recommended                    # Recommended %UserProfile%\.wslconfig
    bench/
      client.py  sweep.py                      # Async benchmark client & grid sweeper
      membw.py  roofline.py  kv_calc.py        # Hardware & memory-ceiling calculators
      gguf_summary.py                          # GGUF tensor-bucket analyzer
      grids/                                   # JSON sweep definitions (offload, kvcache, batching)
    loadtest/
      loadtest.py  report.py                   # Closed/open-loop load tester & report generator
    learnings/
      checkpoint-1.md .. checkpoint-6.md       # Session notes, audit findings & pivot decisions
    results/
      day1.md .. day4.md                       # Active benchmark deliverables
      archive-mmap-baseline/                   # Archived pre-audit mmap-polluted baseline runs
      controlled-repeat-20261224-133335/       # Diagnostic vmstat + GPU trace proving mmap paging
```

---

## 5. Quick Session Checklist (WSL2)

1. Plug in laptop; set Windows power mode to **Best performance**; close browsers/Docker so Windows uses `< 4 GB` RAM.
2. In NVIDIA Control Panel $\rightarrow$ *Manage 3D Settings* $\rightarrow$ set **CUDA - Sysmem Fallback Policy** to **`Prefer No Sysmem Fallback`** (prevents silent PCIe spillover when testing tight VRAM).
3. Inside WSL2 Ubuntu:
   ```bash
   cd ~/inference-lab
   source scripts/env.sh && source .venv/bin/activate
   bash scripts/preflight.sh
   ```
