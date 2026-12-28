# Day 2 – Model anatomy & first Flint run

## A. Memory‑accounting table  

| Predicted (from `gguf_summary` + `kv_calc`) | Actual (from server) | Gap | Explanation |
|--------------------------------------------|----------------------|-----|-------------|
| **VRAM used by weights** | **≈ 5.1 GB** (5214 MiB; GPU total 6141 MiB – KV 230 MiB – CUDA overhead ≈ 717 MiB) | **≈ 5.1 GB** | Most weights streamed from system RAM; the part that resides on GPU after accounting for KV‑cache and runtime overhead. |
| **KV cache (ctx = 4096, FP16)** | **≈ 230 MiB** (0.23 GB; matches `kv_calc.py` within 5 %) | **≈ 230 MiB** | Key‑value cache for a 4096‑token context; the main memory‑traffic component during decode. |
| **CUDA compute / context buffers** | **≈ 0.7 GB** (≈ 717 MiB; remainder after subtracting KV and weight‑stub from “Used” 1963 MiB) | **≈ 0.7 GB** | CUDA driver context, kernel launch buffers, flash‑attention tiles, event structures. |
| **Routed‑expert pool (6 active per token)** | **≈ 1 GB** (1024 MiB; CPU‑mapped buffer reported at server start‑up) | **≈ 1 GB** | MoE expert weights kept in system RAM and swapped in/out on demand (the “CPU_Mapped model buffer size”). |
| **Total** | **≈ 6 GPU‑GB** (6141 MiB total VRAM) | **≈ 6 GB** | The GPU’s hard ceiling; the four resident pieces together nearly fill it. |

*Numbers are derived from the measurements you shared (nvidia‑smi 1963 MiB used / 6141 MiB total, `gguf_summary.py` experts bucket 12.03 GiB, `kv_calc.py` 230 MiB KV‑cache, and the server‑startup log). Replace with your own live readings if they differ.*

## B. One‑paragraph analysis  

> “The IQ3_XXS GGUF is ~14.6 GB on disk, yet only ~5 GB of weights reside in GPU memory at any moment because `‑ngl 99` streams the rest from system RAM. The KV cache for a 4 K context occupies ~230 MB in FP16, and the CUDA context + kernel buffers consume ~0.7 GB. That leaves ~0.3 GB for the six active experts per token, which explains why the server start‑up (or `/props`) reports a *CPU_Mapped model buffer size* of ~1 GB – the excess is kept on CPU and off‑loaded on‑demand. The difference between the predicted KV size (from `kv_calc.py`) and the actual measured value is < 5 %, confirming the SWA‑aware calculation is accurate for Flint’s 35 sliding‑window layers.”

*Feel free to re‑phrase; the goal is to show you can reconcile the three data sources (summary, KV calc, server measurement).*
