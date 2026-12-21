# Checkpoint 2 — Day 2 Learning Summary

**Date:** 2025‑12‑16  
**Session:** Day 2 – Model anatomy & first Flint run  

## What I covered

| Topic | Key takeaway |
|-------|--------------|
| **Model anatomy (GGUF)** | A GGUF file contains metadata + tensors: experts, attention weights, embeddings, router, shared expert. The `gguf_summary.py` tool breaks down bytes by bucket. |
| **KV‑cache** | For a 4096‑token context (FP16, SWA‑aware) the cache is ≈ 230 MiB. It grows linearly with context length; sliding‑window layers (35/49) reduce the size. |
| **VRAM accounting** | - GPU total VRAM: **6141 MiB** (≈ 6 GB) <br> - KV‑cache: **≈ 230 MiB** <br> - CUDA compute / context buffers: **≈ 717 MiB** (overhead) <br> - Routed‑expert pool (CPU‑mapped): **≈ 1024 MiB** (kept in system RAM) <br> - **Weights resident on GPU**: **≈ 5.1 GB** (the rest streamed from system RAM via `‑ngl 99`) |
| **Why the numbers matter** | The table in `results/day2.md` shows how much of the GPU’s 6 GB is occupied by each component, helping you understand bottlenecks (memory‑bound decode, expert off‑load, etc.). |
| **Commands run** | ```bash\n# Environment & preflight\nbash scripts/preflight.sh\n# Download model\nQUANTS=\"UD-IQ3_XXS\" bash scripts/01_download.sh\n# Environment\nsource scripts/env.sh && source .venv/bin/activate\n# Server start\nbash scripts/serve.sh configs/baseline.env\n# Benchmarks\npython bench/membw.py\npython bench/roofline.py ...\n# KV‑cache calculation\npython bench/kv_calc.py --ctx 4096,16384,262144\n# Model summary\npython bench/gguf_summary.py models/flint/flint-v1.1-UD-IQ3_XXS.gguf\n``` |
| **Deliverables** | - `results/day2.md` – memory‑accounting table + one‑paragraph analysis.<br>- `checkpoint-2.md` – this summary file. |

## Next steps (Day 3)

- Run the quantization speed/quality ladder (IQ3 → Q3 → Q4). <br>
- Measure tokens / sec for each rung and record perplexity/KL‑divergence if desired.<br>
- Decide which quant rung fits the 6 GB VRAM budget while preserving acceptable quality.

---
*This checkpoint captures the conceptual work and measurements from Day 2 without running new benchmarks; it builds on the data already collected (nvidia‑smi, gguf_summary.py, kv_calc.py, server start‑up log).*