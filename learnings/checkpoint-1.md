# Checkpoint 1 — Inference Engineering Learning Session

**Date:** 2025-12-13
**Session:** Day 0-1 concepts, hands-on benchmarking, mental model building

---

## Hardware Context

| Component | Spec |
|-----------|------|
| GPU | RTX 4050 Laptop (6 GB VRAM, 192 GB/s bandwidth) |
| CPU | i5-13420H (4 P-cores + 4 E-cores, 12 threads) |
| RAM | 16 GB DDR4-3200 dual-channel (theoretical 51.2 GB/s, measured 40.9 GB/s plateau) |
| Environment | WSL2 Ubuntu, llama.cpp built with CUDA |

---

## Day 0: Environment Setup (Completed)

- WSL2 configured with 11 GB RAM, 12 processors, swap 4 GB, autoMemoryReclaim=disabled
- CUDA toolkit installed in WSL (driver from Windows)
- llama.cpp built with CUDA support (arch 89)
- Python venv created, dependencies installed
- Preflight checks pass

---

## Day 1: The Mental Model — Prefill vs Decode

### The Golden Formula

```
Decode speed (tokens/sec) = Memory Bandwidth (GB/s) ÷ Active Weights per Token (GB)
```

This single formula explains most of inference engineering.

### Two Phases of Generation

| Phase | What Happens | Bottleneck | Throughput |
|-------|--------------|------------|------------|
| **Prefill** | Process entire prompt at once via parallel matrix multiplication | **Compute** (GPU TFLOPS) | ~2,900 tok/s (constant regardless of prompt length) |
| **Decode** | Generate one token at a time, reading all weights each step | **Memory Bandwidth** (VRAM GB/s) | ~55 tok/s (constant regardless of prompt length) |

### Key Insight: Throughput vs Total Time

| Metric | Scales with Prompt Length? |
|--------|---------------------------|
| Prefill **throughput** (tok/s) | ❌ NO — stays ~2,900 |
| Prefill **total time** | ✅ YES — linear (2x tokens = 2x time) |
| Decode **throughput** (tok/s) | ❌ NO — stays ~55 |
| Time-to-first-token (TTFT) | ✅ YES — dominated by prefill time |

### Why Prefill Throughput Is Constant

- Entire prompt processed as **one giant matrix** `[seq_len × hidden_dim]`
- GPU does **one parallel matrix multiply** per layer
- Work ∝ seq_len, Time ∝ seq_len → Throughput = seq_len / Time = constant
- Tokens are **rows in a matrix**, processed simultaneously through all 32 layers

### Why Decode Is Memory-Bound

- Each token: read ~2.7 GB weights from VRAM → compute → write tiny KV cache
- VRAM bandwidth = 192 GB/s → theoretical ceiling = 192 / 2.7 ≈ 71 tok/s
- Measured 55 tok/s = **78% efficiency**
- Missing 22%: kernel launch overhead, KV cache reads/writes, clock throttling, flash attention overhead

---

## Experimental Results

### RAM Bandwidth (membw.py)
```
threads=1   17.0 GB/s
threads=2   25.9 GB/s
threads=4   32.1 GB/s
threads=6   34.3 GB/s
threads=8   38.0 GB/s
threads=12  40.9 GB/s  ← plateau (use this for --ram-bw)
```

### llama-bench Results (Qwen3.5-4B UD-Q4_K_XL, -ngl 99, -fa 1)

| Test | 512 tokens | 1024 tokens | 2048 tokens |
|------|------------|-------------|-------------|
| **Prefill (pp)** | 2,899 tok/s | 2,876 tok/s | 3,010 tok/s |
| **Decode (tg128)** | 55.3 tok/s | 54.5 tok/s | 54.7 tok/s |

**TTFT calculation:**
- 512 tokens: 512/2899 + 1/55.3 ≈ 0.18 + 0.02 = **0.20 s**
- 1024 tokens: 1024/2876 + 1/54.5 ≈ 0.36 + 0.02 = **0.38 s**
- 2048 tokens: 2048/3010 + 1/54.7 ≈ 0.68 + 0.02 = **0.70 s**

### Roofline Analysis
```bash
python bench/roofline.py --file-gb 2.7 --total-params-b 4.21 --active-params-b 4.21 --ram-bw 200 --gpu-share 1.0 --measured 55.3
```
```
avg bits/weight ~ 5.13   active bytes per token ~ 2.70 GB
gpu_share=1.00  ceiling ~ 71.1 tok/s   measured 55.3 = 78% of ceiling
```
Note: Used --ram-bw 200 (≈VRAM bandwidth) not 40.9 (system RAM) because -ngl 99 puts all weights on GPU.

---

## Tokenization Basics

- **Tokens ≠ words** — subword chunks (BPE algorithm)
- **vocab_size** ≈ 152,000 (Qwen3.5-4B) — fixed dictionary size
- **Token IDs** = indices into embedding table [vocab_size × hidden_dim]
- Tokenizer runs on CPU, microseconds latency — not inference bottleneck

---

## Model Dimensions (Qwen3.5-4B)

| Parameter | Value | Inference Relevance |
|-----------|-------|---------------------|
| vocab_size | ~152,000 | Embedding + output head memory |
| hidden_dim (d_model) | 3,584 | **Everything**: KV cache, matrix sizes, bandwidth |
| num_layers | 32 | More layers = more weight memory + KV + compute |
| num_heads | 32 | Attention parallelism |
| num_kv_heads | 4 | **GQA** — 8× smaller KV cache than 32 heads |
| head_dim | 112 | hidden_dim / num_heads |
| context_length | 32,768 | KV cache scales linearly with this |

---

## KV Cache (Key-Value Cache)

### What It Is
Short-term memory for attention. Stores Key and Value vectors for each past token so they don't need recomputation.

### Shape (Per Layer, FP16)
```
[batch_size × num_kv_heads × seq_len × head_dim]
= [batch × 4 × seq_len × 112] elements
= batch × seq_len × 1,792 bytes per layer
```

### Total VRAM (32 layers, FP16)
```
KV_total ≈ batch × seq_len × 57 KB
```

| Batch | Context | KV Cache (FP16) |
|-------|---------|-----------------|
| 1 | 4,096 | ~230 MB |
| 4 | 4,096 | ~920 MB |
| 1 | 32,768 | ~1.8 GB |
| 4 | 32,768 | **~7.2 GB** (exceeds 6 GB VRAM!) |

### Knobs That Reduce KV Cache
- **KV quantization** (`-ctk q8_0`, `-ctv q8_0`) → 2× smaller
- **GQA** (4 KV heads vs 32) → 8× smaller
- **Sliding window** (Flint: 35/49 layers only keep last 513 tokens)
- **Smaller context** (`-c` flag)

---

## Batch Size

### Two Types
| Type | Flag | Meaning |
|------|------|---------|
| **Logical batch** | `-b` / `--parallel` | Concurrent users/sequences |
| **Physical micro-batch** | `-ub` | GPU kernel size (must divide `-b`) |

### llama-bench Defaults
- `-b 2048 -ub 512` (large for prefill throughput)
- **Explicit `-b 1 -ub 1` kills prefill throughput** (GPU starved)

### Correct Benchmark Commands

```bash
# Prefill throughput (compute-bound) — USE LARGE BATCH
llama-bench -m <model> -ngl 99 -fa 1 -p 512 -n 1 -r 3 -b 2048 -ub 512
# Expected: ~2,900 tok/s

# Decode throughput (memory-bound) — batch doesn't matter
llama-bench -m <model> -ngl 99 -fa 1 -p 1 -n 128 -r 3 -b 1 -ub 1
# Expected: ~55 tok/s

# Multi-user decode (batch 4)
llama-bench -m <model> -ngl 99 -fa 1 -p 1 -n 128 -r 3 -b 4 -ub 4
# Expected: ~55 tok/s per user, aggregate ~220 tok/s
```

### Batch Size Trade-off
```
Throughput ↑ with batch size (weights read once, shared across users)
TTFT ↑ with batch size (more prefill work queued)
VRAM ↑ linearly with batch size (KV cache)
```

**SLO (Service Level Objective)**: Target you promise to meet, e.g., "TTFT p95 < 2s, throughput > 30 tok/s/user"

---

## Inference Engineer's Mental Model (What to Know Cold)

| Need the Number | Don't Need Deep Knowledge |
|-----------------|---------------------------|
| hidden_dim (d_model) | Tokenizer training / BPE |
| num_layers | Embedding lookup details |
| num_kv_heads (GQA) | Pre-training loss curves |
| context_length | Model architecture design |
| quantization (bits/weight) | |
| VRAM bandwidth | |
| KV cache formula | |

---

## Commands Run This Session

```bash
# Environment
bash scripts/preflight.sh
python bench/membw.py

# Benchmarks
llama-bench -m <model> -ngl 99 -fa 1 -p 512 -n 128 -r 3 -fa 1
llama-bench -m <model> -ngl 99 -fa 1 -p 512 -n 1 -r 3 -b 2048 -ub 512
llama-bench -m <model> -ngl 99 -fa 1 -p 1 -n 128 -r 3 -b 1 -ub 1
llama-bench -m <model> -ngl 99 -fa 1 -p 1 -n 128 -r 3 -b 4 -ub 4

# Roofline
python bench/roofline.py --file-gb 2.7 --total-params-b 4.21 --active-params-b 4.21 --ram-bw 200 --gpu-share 1.0 --measured 55.3
```

---

## Next Steps (Day 2+)

1. **Day 2**: Model anatomy — `gguf_summary.py`, `kv_calc.py`, first Flint run
2. **Day 3**: Quantization ladder (IQ3, Q3, Q4) — speed vs quality vs fit
3. **Day 4**: MoE offload (`--n-cpu-moe`) and thread tuning
4. **Day 5**: KV cache deep dive, quantization, flash attention
5. **Day 6**: Batching, continuous batching, prefix caching
6. **Day 7**: Speculative decoding
7. **Day 8**: Production server config, observability
8. **Day 9**: Load testing (closed/open loop)
9. **Day 10**: Report writing

---

## Hazy Concepts to Revisit

- [ ] KV cache deep dive (formula, quantization, sliding window)
- [ ] hidden_dim → how it drives everything
- [ ] GQA / num_kv_heads → KV cache reduction
- [ ] Quantization types (K-quants, I-quants, UD-quants)
- [ ] Flash attention mechanics
- [ ] MoE expert offload (--n-cpu-moe)
- [ ] Continuous batching / slots / parallel