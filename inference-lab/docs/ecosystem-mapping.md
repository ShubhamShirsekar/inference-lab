# Ecosystem Mapping, Open-Issues Audit & Lab Pivot

**Date:** 2026-12-27 (Updated: 2026-12-28)  
**Core Reference Repositories:**
1. [`sudoingX/qwen4-35b-mtp`](https://github.com/sudoingX/qwen4-35b-mtp) — Qwen4-35B-A3B native Multi-Token Prediction (MTP) speculative decoding toolkit & multi-hardware benchmarks on `llama.cpp`.
2. [`magnitudedev/magnitude`](https://github.com/magnitudedev/magnitude) — Rust-based local inference engine with 3-tier GPU/RAM/SSD streaming, per-chip kernel compilation, and 1-click agent integration.
3. [`JustVugg/colibri`](https://github.com/JustVugg/colibri) — Pure-C, zero-dependency hierarchical MoE inference engine with hot/warm/cold LRU expert caching across VRAM, RAM, and NVMe SSD.
4. [`doublewordai/inference-stack`](https://github.com/doublewordai/inference-stack) — Engine-agnostic Kubernetes/Helm serving framework built around the Onwards AI Gateway for vLLM, SGLang, and TensorRT-LLM.

**Validated Expansion & OSS Contribution Shortlist (`README.md` + `CONTRIBUTING.md` Verified):**
5. [`AlexsJones/llmfit`](https://github.com/AlexsJones/llmfit) — Rust + Python hardware detector, GGUF/model VRAM+RAM fit analyzer, and `ratatui` terminal UI (`MIT`).
6. [`mostlygeek/llama-swap`](https://github.com/mostlygeek/llama-swap) — Lightweight OpenAI-compatible proxy for on-demand hot-swapping across local `llama-server` and inference backends (`MIT`).
7. [`vllm-project/guidellm`](https://github.com/vllm-project/guidellm) — Pure-Python SLO-aware LLM inference benchmarking and load-testing platform for OpenAI-compatible servers (`Apache-2.0`).
8. [`V3sr/chonk.cpp`](https://github.com/V3sr/chonk.cpp) — Single-GPU CUDA & Vulkan sparse MoE GGUF inference engine with RAM/NVMe offload and cold/warm parity benchmarks (`MIT`).
9. [`containers/ramalama`](https://github.com/containers/ramalama) — Python CLI orchestrating hardware-detected local model serving across `llama.cpp` and `vLLM` (`MIT`).

---

## 1. Where `inference-lab` Sits in the Ecosystem

These nine projects span the distinct layers of modern local and cluster LLM inference:

| Layer | Reference Project | Focus |
| :--- | :--- | :--- |
| **Model-Specific Decoding Tuning** | `sudoingX/qwen4-35b-mtp` | Native MTP speculative decoding flags, context-depth probing, and A/B speedups on `llama.cpp`. |
| **Productized Local Consumer Engine** | `magnitudedev/magnitude` | 3-tier GPU/RAM/SSD expert prefetching, auto-tuned kernels, and 1-click local agent setup. |
| **Bare-Metal Hierarchical MoE Engine** | `JustVugg/colibri` | Pure-C zero-dep VRAM/RAM/NVMe LRU expert streaming (`pread`, `O_DIRECT`, `mmap`) for 200B–744B+ models. |
| **Single-GPU Sparse MoE GGUF Engine** | `V3sr/chonk.cpp` | CUDA/Vulkan sparse MoE GGUF execution (95B–560B+) with RAM/NVMe spill, draft speculation, and cold/warm parity gates. |
| **Hardware Fit & Terminal Model Selector** | `AlexsJones/llmfit` | Cross-platform GPU/RAM detection, model memory-fit scoring (`llmfit-core`), and `ratatui` terminal UX (`llmfit-tui`). |
| **Local OpenAI Process Router / Gateway** | `mostlygeek/llama-swap` | Single-node OpenAI-compatible proxy that hot-swaps `llama-server` / local LLM processes on demand. |
| **Multi-Engine Local Container CLI** | `containers/ramalama` | Hardware-aware Python orchestration wrapping `llama.cpp` and `vLLM` behind reproducible container runtimes. |
| **SLO-Aware Inference Benchmarking** | `vllm-project/guidellm` | Closed/open-loop request generation, TTFT/ITL percentiles, and goodput SLO evaluation against OpenAI endpoints. |
| **Cluster Serving Control Plane** | `doublewordai/inference-stack` | Declarative Helm deployments, model groups, and unified OpenAI-compatible gateway routing across vLLM/SGLang/TensorRT-LLM. |
| **Roofline-Verified Lab & 1-Click Auto-Configurator** | **`inference-lab` (this repo)** | First-principles hardware/memory accounting, fail-fast OS/GPU telemetry & parity gates, reproducible closed/open-loop load testing, and a hardware-adaptive 1-click configurator spanning local laptops and free-tier cloud GPUs (Colab/Kaggle). |

---

## 2. Overlap & Distinction Tables

### 2.1 `sudoingX/qwen4-35b-mtp` vs. `inference-lab`

| Dimension | Overlap | Distinction |
| :--- | :--- | :--- |
| **Inference Runtime** | Both run on upstream `llama.cpp` (`llama-server`) with GGUF models, `-fa on`, and quantized KV caches (`-ctk q8_0 -ctv q8_0`). | `qwen4-35b-mtp` is a focused serve/probe/depth A/B toolkit for one model family; `inference-lab` is a full systems engineering harness covering roofline math, quant KLD/perplexity, offload sweeps, and concurrency load testing. |
| **Core Speedup Lever** | Both accelerate memory-bandwidth-bound MoE decode. | `qwen4-35b-mtp` centers on native MTP speculative decoding (`--spec-type draft-mtp --spec-draft-n-max 2`, ~1.45×–2× speedup). Flint v1.1 has no MTP head, so `inference-lab` focuses on VRAM/RAM expert partitioning, zero-paging loading (`--load-mode none`), P-core pinning, and n-gram lookup speculation—while extending Day 7 to validate MTP on MTP-capable models. |
| **Target Hardware** | Both benchmark real accessible hardware rather than H100 clusters. | `qwen4-35b-mtp` targets larger VRAM/unified memory rigs (RTX 3090, RTX 5090 laptop, Tesla T4, AMD Strix Halo). `inference-lab` starts from an extreme 6 GB VRAM + 10 GiB WSL2 RAM envelope and generalizes to free-tier Colab (T4) and Kaggle (2×T4) GPUs. |
| **Benchmarking Rigor** | Both perform A/B speed comparisons and probe behavior across context depths. | `inference-lab` adds multi-user concurrency (`--parallel`), open-loop Poisson arrivals, TTFT/ITL p50/p95/p99, goodput SLOs, and automated OS paging verification. |

### 2.2 `magnitudedev/magnitude` vs. `inference-lab`

| Dimension | Overlap | Distinction |
| :--- | :--- | :--- |
| **Mission & UX** | Both run large open-weight MoE models on consumer hardware and integrate with local coding agents (Pi, OpenCode, Claude Code, Cline, Cursor) via OpenAI-compatible APIs. | Magnitude ships a complete end-user Rust engine + CLI/Desktop app (`magnitude hardware`, `models recommend`, 1-click agent integration). `inference-lab` prioritizes transparent, auditable hardware math and wraps standard runtimes (`llama.cpp`, plus vLLM/SGLang on cloud GPUs) with a hardware-adaptive 1-click configurator. |
| **Memory Hierarchy** | Both split MoE weights across memory tiers to bypass small VRAM limits. | `inference-lab` enforces a **2-tier VRAM + RAM zero-SSD-paging regime** (`--load-mode none`, `bi = 0`) for high single-stream decode speed on 30B–40B MoEs. Magnitude uses a **3-tier GPU + RAM + NVMe SSD** streaming design with predictive expert prefetching. |
| **Engine & Kernels** | Both target hardware-specific efficiency (CUDA, AVX-VNNI) and include Rust in their stack (`inference-lab` Leg 3 TUI/load tester). | Magnitude is a standalone Rust engine with automatic per-chip kernel compilation across Metal/CUDA/AMD/Intel/CPU. `inference-lab` builds on upstream `llama.cpp` first, then profiles and optimizes targeted C++ MoE hot paths in Leg 3. |
| **Transparency & Budgets** | Both aim to make local model configuration effortless. | `inference-lab` exposes explicit roofline calculations, perplexity/KLD trade-offs, and **user-configurable RAM/VRAM safety reserves** instead of opaque auto-allocation. |

### 2.3 `JustVugg/colibri` vs. `inference-lab`

| Dimension | Overlap | Distinction |
| :--- | :--- | :--- |
| **MoE Architecture & Format** | Both exploit sparse MoE activation and consume standard GGUF files directly without reconversion. | `inference-lab` uses static layer-level expert offload (`--n-cpu-moe N`) inside `llama.cpp`. Colibri implements dynamic hot/warm/cold LRU expert caching across VRAM, RAM, and NVMe SSD. |
| **OS Storage & `mmap` Handling** | Both identified OS `mmap` page-cache bloat / working-set thrashing as a primary failure mode on consumer machines. | `inference-lab` eliminates disk I/O during inference via `--load-mode none` + a `/proc/vmstat` zero-paging gate. Colibri supports 200B–744B models that cannot fit in RAM via explicit `pread`, `O_DIRECT` (`DIRECT=1`), and zero-copy `mmap` NVMe streaming. |
| **Codebase & Observability** | Both expose live inference telemetry (TTFT, decode speed, residency) and an OpenAI-compatible server. | Colibri is a pure-C zero-dependency engine supporting CUDA, Vulkan, and Metal with an embedded web dashboard (`./coli web`). `inference-lab` pairs a Python/Rust telemetry & load-test harness with `llama.cpp` and targeted C++ kernel profiling. |
| **Speed vs. Scale Trade-off** | Both measure real-world throughput honestly on consumer hardware. | `inference-lab` optimizes interactive latency (`< 5s` TTFT, `18–32+ tok/s` baseline, `40–50 tok/s` stretch) on ~40B MoEs; Colibri trades speed (sub-1 to a few tok/s under SSD streaming) to run frontier 200B–744B+ models locally. |

### 2.4 `doublewordai/inference-stack` vs. `inference-lab`

| Dimension | Overlap | Distinction |
| :--- | :--- | :--- |
| **Serving Contract** | Both present a unified OpenAI-compatible API with human-readable model aliases (`--alias` vs. Onwards model groups) and Prometheus-compatible `/metrics`. | `doublewordai/inference-stack` is a multi-node Kubernetes/Helm **control plane** (Onwards AI Gateway, replica scaling, rolling updates). `inference-lab` is a **data-plane performance & verification lab** focused on extracting maximum hardware efficiency from a node. |
| **Backend Engines** | Both treat inference engines as swappable components behind a standard API. | `inference-stack` targets datacenter GPU engines (**vLLM, SGLang, TensorRT-LLM**). `inference-lab` starts with **`llama.cpp`** on consumer laptop hardware and extends to **vLLM/SGLang** on free-tier cloud GPUs (Colab/Kaggle) using the exact same load-test harness. |
| **Configuration Model** | Both separate declarative serving profiles from application code. | `inference-stack` uses Helm `values.yaml` for clusters; `inference-lab` is evolving from static `.env` profiles into a **hardware-aware auto-configurator** that preserves low-level engine knobs while keeping client agents decoupled. |
| **Load & Reliability** | Both target production SLO metrics (TTFT, queueing, saturation, throughput). | `inference-lab` actively generates closed-loop and open-loop Poisson load and certifies goodput SLOs; `inference-stack` provides the routing and deployment topology those load tests evaluate. |

---

## 3. Open-Issues Audit Across Reference Repositories

Reviewing reported issues and operational failure modes across the four ecosystems reveals five recurring systems bugs—many of which mirror the exact failures we uncovered in our own [Checkpoint 5 audit](../learnings/checkpoint-5.md):

| Failure Mode | Observed Across Reference Repos | How `inference-lab` Addresses It Directly |
| :--- | :--- | :--- |
| **1. Opaque Memory Budgeting & VRAM Underutilization** | `magnitude` issues (`#374`, `#382`) reported auto-placement pinning MoEs to RAM while leaving 50%+ of VRAM idle and crashing decode to 0.5–6 tok/s; `#388` requested configurable RAM/VRAM safety reserves instead of hardcoded OS floors (e.g., 512 MiB Windows floor); `#832` reported host-RAM runaway stalls at 1–3% load; `qwen4-35b-mtp` ecosystem hits OOM on deep contexts + MTP. | **Deterministic Budget Planner + Explicit Reserves:** Compute exact VRAM/RAM/KV/compute buffers from GGUF metadata before launch, enforce user-configurable `--ram-reserve-gb` and `--vram-reserve-gb` safety floors, and reconcile predicted vs. actual startup buffers automatically. |
| **2. Silent Hardware / Memory Fallbacks** | `colibri` issue (`#2846`) showed Vulkan/driver init failures silently falling back to CPU-only execution without failing preflight; our own WSL2 lab hit silent Windows WDDM Shared GPU Memory spillover (`N <= 29`) and silent `mmap` SSD paging (`51.4 GiB` read across 8 prompts). | **Fail-Fast Preflight & OS/GPU Telemetry Gate (`bench/telemetry.py`):** Abort or tag runs `INVALID` if GPU backend fails to initialize, WDDM Sysmem spillover occurs, `/proc/vmstat` records `bi > 0` disk paging during generation, or expected SIMD (`AVX-VNNI`) is inactive. |
| **3. Silent Numerical Corruption & Speculative Loops** | `colibri` issue (`#2716`) documented CUDA backend precision corruption (garbled digits/decimals vs. exact CPU output); Qwen4 MTP updates surfaced repetitive tool-calling loops / reasoning regressions at aggressive draft widths. | **Automated Parity & Stability Gate:** Run a fast greedy CUDA-vs-CPU token sanity check on new model/backend combos, and validate speculative/MTP draft depths (`--spec-draft-n-max`) for *both* net tok/s speedup and output/tool-call stability. |
| **4. KV Slot Leaks & Fragile Auto-Tuning** | `colibri` reported mid-generation client disconnects leaking KV slots (hanging subsequent requests) and `coli tune` failing calibration (`"engine reported no decode speed"`). | **Disconnect & Soak Verification:** Add a mid-stream abort/disconnect test to Day 8 soak checks to confirm slot reclamation, and record median/min/max + full startup logs on every sweep cell so tuning never trusts a single noisy sample. |
| **5. WSL2 Bridging & Abstraction Trade-Offs** | `magnitude` documented WSL2 startup/loopback friction requiring explicit base-URL bridging; `doublewordai/inference-stack` notes single-active-model-per-group constraints and engine-agnostic abstractions hiding low-level flags. | **Transparent Multi-Target Profiles + 1-Click Agent Export:** Support explicit profiles for **WSL2/Windows laptops**, **native Linux**, and **free-tier cloud GPUs (Colab T4 / Kaggle 2×T4)**, exposing every generated engine flag transparently while exporting 1-click OpenAI-compatible configs for local agents (Pi, OpenCode, Claude Code, Cursor). |

---

## 4. Pivoted Lab Direction

Rather than rebuilding another standalone C/Rust engine from scratch or staying locked to a single hardcoded laptop config, `inference-lab` pivots into a **three-leg open-source engineering program**:

1. **Leg 1 — Verified Systems Baseline & Telemetry Gates (In Progress):**
   - Finish `bench/telemetry.py` (fail-fast preflight, `/proc/vmstat` zero-paging gate, WDDM spillover check, SIMD/buffer log audit, CUDA-vs-CPU parity sanity check).
   - Complete clean Days 2–10 on Flint v1.1 (`--load-mode none`, P-core pinning, configurable RAM/VRAM reserves, KV disconnect soak test, closed/open-loop load tests, and final report).
2. **Leg 2 — Hardware-Adaptive 1-Click Auto-Configurator & Multi-Tier Portability (New Core Pivot):**
   - Generalize `gguf_summary.py`, `kv_calc.py`, `membw.py`, and `roofline.py` into a **model-agnostic auto-configurator** that inspects any GGUF + probes host hardware (local laptop or free Colab T4 / Kaggle 2×T4), respects explicit RAM/VRAM reserve limits, detects MTP heads automatically, runs a 30-second roofline + parity + zero-paging verification gate, and outputs 1-click configs for `llama.cpp` (and `vLLM`/`SGLang` on cloud GPUs) + local coding agents behind a lightweight OpenAI-compatible gateway.
3. **Leg 3 — Low-Level C++ Kernel Optimization & Rust TUI/Load Tester (Deep Systems Track):**
   - Profile Flint / MoE hot paths in `llama.cpp` with `perf` + Nsight Systems (L2-fused `gate+up+down` MoE loops, AVX-VNNI verification, async CUDA/CPU overlap).
   - Build a low-overhead Rust terminal reasoning client & live telemetry HUD (`tokio` + `reqwest` + `ratatui`).

---

## 5. Validated Expansion Shortlist (`README.md` & `CONTRIBUTING.md` Audit)

To support upstream open-source contributions alongside Legs 1–3, we validated five active repositories directly aligned with `inference-lab`'s memory-fit budgeting, gateway routing, SLO load testing, and sparse MoE serving tracks:

| Repository | Stack & License | Overlap with `inference-lab` | Distinction | Validated `CONTRIBUTING.md` Criteria |
| :--- | :--- | :--- | :--- | :--- |
| [`AlexsJones/llmfit`](https://github.com/AlexsJones/llmfit) | Rust (`ratatui`) + Python stdlib (`MIT`) | Hardware probing, VRAM+RAM model fit scoring (`llmfit-core`), and terminal TUI (`llmfit-tui`) — mirrors Leg 2 `--check-model` and Leg 3 `ratatui` HUD. | `llmfit` ranks fit across a scraped catalog DB; `inference-lab` inspects raw GGUF tensor/SWA/KV metadata directly and certifies zero OS paging at runtime. | No CLA; focused 1-topic PRs against `main`; `cargo fmt`, `make clippy`, `make test` (Python `scripts/` use stdlib only). |
| [`mostlygeek/llama-swap`](https://github.com/mostlygeek/llama-swap) | Go (`MIT`) | Lightweight OpenAI-compatible local proxy hot-swapping `llama-server` / inference processes — mirrors Leg 2 alias routing. | `llama-swap` manages process lifecycle & model switching; `inference-lab` auto-tunes the underlying `--n-cpu-moe`, KV quant, and reserve flags. | No CLA; welcomes human-reviewed AI-assisted PRs; squashed commit matching `docs/development/commit-rules.md` + reproducing test for bug fixes. |
| [`vllm-project/guidellm`](https://github.com/vllm-project/guidellm) | Python 3.11+ (`Apache-2.0`) | Closed/open-loop traffic generation, TTFT/ITL percentiles, and goodput SLO evaluation — mirrors `loadtest/loadtest.py` & `report.py`. | `guidellm` is a client-side HTTP benchmark suite; `inference-lab` couples client load tests with host `/proc/vmstat` paging, `nvidia-smi` P-state, and startup-log gates. | No CLA; `tox -e lint-check` (`ruff` formatting/linting, `mypy` type checks, and `pytest` unit tests). |
| [`V3sr/chonk.cpp`](https://github.com/V3sr/chonk.cpp) | C/C++/CUDA/Vulkan + Python (`MIT`) | Single-GPU sparse MoE GGUF execution with RAM/NVMe offload, draft speculation, and cold/warm + token-parity gates — mirrors Legs 1 & 3. | `chonk.cpp` is a custom engine targeting 95B–560B+ MoEs; `inference-lab` certifies upstream `llama.cpp` (+ `vLLM`/`SGLang`) from 6 GB laptops to cloud GPUs. | No CLA; `python -m pytest -q tests/test_launcher.py` for launcher PRs; paired cold/warm benchmarks + exact token-match counts for engine PRs. |
| [`containers/ramalama`](https://github.com/containers/ramalama) | Python (`MIT`) | Hardware-detected local serving orchestration spanning both `llama.cpp` and `vLLM` — mirrors Leg 2 multi-engine portability. | `ramalama` isolates runtimes inside Podman/Docker containers; `inference-lab` targets bare-metal/WSL2 roofline efficiency and explicit RAM/VRAM reserve math. | DCO sign-off (`git commit -s`), `pytest` test coverage, and explicit `Assisted-by:` trailer for AI-assisted commits. |
