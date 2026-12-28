# Checkpoint 6 — Ecosystem Audit, Open-Issues Review & Lab Pivot

**Date:** 2026-12-27  
**Reference Document:** [`../docs/ecosystem-mapping.md`](../docs/ecosystem-mapping.md)

---

## 1. Why We Audited the Ecosystem Now

Before starting the clean Leg 1 rerun after Checkpoint 5, we mapped `inference-lab` against four active open-source inference projects spanning the full stack:

1. [`sudoingX/qwen4-35b-mtp`](https://github.com/sudoingX/qwen4-35b-mtp) — `llama.cpp` MTP speculative decoding & multi-hardware A/B probing.
2. [`magnitudedev/magnitude`](https://github.com/magnitudedev/magnitude) — Rust 3-tier (GPU/RAM/SSD) consumer inference engine with 1-click agent integration.
3. [`JustVugg/colibri`](https://github.com/JustVugg/colibri) — Pure-C zero-dependency hierarchical MoE streaming engine (VRAM/RAM/NVMe LRU cache).
4. [`doublewordai/inference-stack`](https://github.com/doublewordai/inference-stack) — Kubernetes/Helm serving control plane (Onwards AI Gateway + vLLM/SGLang/TensorRT-LLM).

Full Overlap vs. Distinction tables and architectural comparisons live in [`docs/ecosystem-mapping.md`](../docs/ecosystem-mapping.md).

---

## 2. Key Patterns Found in Open Issues Across These Projects

Inspecting reported issues and operational failure modes across the four repositories surfaced five recurring pain points that directly validate—and sharpen—what we discovered in Checkpoint 5:

1. **Silent or Broken Memory Allocation (`magnitude` `#374`, `#382`, `#388`, `#832`; Qwen4 long-context OOM):**
   - Auto-placement heuristics frequently under-fill VRAM, over-commit host RAM, or rely on hardcoded OS memory floors instead of user-configurable reserves.
2. **Silent Hardware & Memory Fallbacks (`colibri` `#2846`; Windows WDDM Sysmem fallback; `mmap` paging):**
   - Engines often silently degrade to CPU-only execution, PCIe shared memory, or SSD paging instead of failing preflight loudly.
3. **Silent Numerical & Speculative Regressions (`colibri` `#2716`; Qwen4 MTP tool-call loops):**
   - CUDA kernel precision bugs can corrupt output tokens while CPU runs cleanly, and aggressive speculative draft depths can raise tok/s while degrading agentic reliability.
4. **Mid-Stream Disconnect KV Slot Leaks & Noisy Auto-Tuning (`colibri` KV slot / `coli tune` reports):**
   - Aborted streaming clients can hang KV slots if not tested under disconnect stress, and single-sample auto-tuners easily pick polluted configurations.
5. **Single-Hardware Lock-In vs. Opaque Abstractions (`magnitude` WSL2 bridging; `doublewordai/inference-stack` engine flags):**
   - High-level gateways cleanly decouple clients, but users still need transparent, auditable hardware profiles across local laptops (WSL2/Linux/Windows) and free-tier cloud GPUs (Colab T4 / Kaggle 2×T4).

---

## 3. Concrete Pivot Decisions for `inference-lab`

1. **Upgrade `bench/telemetry.py` into a 4-Check Certification Gate:**
   - **Check 1 (Preflight / No Silent Fallback):** Verify active CUDA device, no WDDM Sysmem fallback, active SIMD (`AVX-VNNI`), and exact buffer reconciliation (`CUDA0`, `CPU`, `KV`).
   - **Check 2 (Zero-Paging Gate):** Read `/proc/vmstat` before/after every run; tag `CONTAMINATED_PAGING` if `bi > 0`.
   - **Check 3 (Configurable Safety Reserves):** Parameterize `--ram-reserve-gb` and `--vram-reserve-gb` instead of hardcoding OS floors.
   - **Check 4 (Parity & Disconnect Gate):** Add a quick greedy CUDA-vs-CPU token parity check plus a mid-stream client-abort soak test to catch KV slot leaks.
2. **Add a Dedicated Leg 2: Hardware-Adaptive 1-Click Auto-Configurator & Multi-Hardware Portability:**
   - Generalize `gguf_summary.py`, `kv_calc.py`, `membw.py`, and `roofline.py` to support **any GGUF model** (including automatic detection of embedded MTP heads for `--spec-type draft-mtp`).
   - Add first-class hardware profiles for **local laptops (RTX 4050 6 GB WSL2/Linux/Windows)** and **free-tier cloud GPUs (Colab T4 16 GB, Kaggle 2×T4 32 GB)** so the same load tester (`loadtest.py`) benchmarks `llama.cpp`, `vLLM`, and `SGLang` side-by-side.
   - Generate 1-click OpenAI-compatible configs for local coding agents (Pi, OpenCode, Claude Code, Cursor) behind a clean alias/gateway layer.
3. **Preserve Leg 3 (formerly Leg 2) for Deep C++ Kernel & Rust Tooling:**
   - Keep `perf` / Nsight Systems MoE kernel optimization (`ik_llama.cpp` / `KTransformers` techniques) and the Rust terminal reasoning TUI as Leg 3 once the auto-configurator and clean baseline are shipping.
