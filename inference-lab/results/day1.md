# Day 1 Results: Roofline Analysis

## Outputs:
```
(.venv) root@Shubham:~/inference-lab# bash scripts/preflight.sh
PASS  12 vCPUs visible
PASS  WSL RAM >= 10 GiB
PASS  lab is on ext4, not /mnt/c
PASS  nvidia-smi sees the GPU
PASS  GPU idle VRAM < 300 MiB
PASS  nvcc (CUDA toolkit) present
PASS  cmake + git present

Model name:                              13th Gen Intel(R) Core(TM) i5-13420H
Thread(s) per core:                      2
Core(s) per socket:                      6
L3 cache:                                12 MiB (1 instance)
               total        used        free      shared  buff/cache   available
Mem:            10Gi       809Mi       493Mi       9.5Mi       9.6Gi       9.9Gi
/dev/sdd       1007G   75G  881G   8% /
Windows-side reminder: Task Manager should show < ~4 GB used before you start (Docker Desktop and browsers closed).
```

```
(.venv) root@Shubham:~/inference-lab# python bench/membw.py
threads= 1  read bandwidth ~   17.0 GB/s
threads= 2  read bandwidth ~   25.9 GB/s
threads= 4  read bandwidth ~   32.1 GB/s
threads= 6  read bandwidth ~   34.3 GB/s
threads= 8  read bandwidth ~   38.0 GB/s
threads=12  read bandwidth ~   40.9 GB/s
Use the plateau value as --ram-bw in roofline.py (it is a floor; llama.cpp kernels may do slightly better).
```

```
(.venv) root@Shubham:~/inference-lab# llama-bench -m "/mnt/c/Users/shubh/.cache/huggingface/hub/models--unsloth--Qwen3.5-4B-GGUF/snapshots/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-UD-Q4_K_XL.gguf" -ngl 99 -p 512 -n 128 -r 3 -fa 1
ggml_cuda_init: found 1 CUDA devices (Total VRAM: 6140 MiB):
  Device 0: NVIDIA GeForce RTX 4050 Laptop GPU, compute capability 8.9, VMM: yes, VRAM: 6140 MiB
| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------: | -------------------: |
| qwen35 4B Q4_K - Medium        |   2.70 GiB |     4.21 B | CUDA       |  99 |   1 |           pp512 |     2898.90 ± 259.97 |
| qwen35 4B Q4_K - Medium        |   2.70 GiB |     4.21 B | CUDA       |  99 |   1 |           tg128 |         55.29 ± 0.11 |

build: 756aea708 (13132)
```

```
(.venv) root@Shubham:~/inference-lab# python bench/roofline.py --file-gb 2.7 --total-params-b 4.21 --active-params-b 4.21 --ram-bw 200 --gpu-share 1.0 --measured 55.3
avg bits/weight ~ 5.13   active bytes per token ~ 2.70 GB
  gpu_share=1.00  ceiling ~   71.1 tok/s   measured 55.3 = 78% of ceiling
```

## Hardware
- GPU: RTX 4050 Laptop (6 GB VRAM, 192 GB/s)
- CPU: i5-13420H (4P+4E cores)
- RAM: 16 GB DDR4-3200 dual-channel (theoretical 51.2 GB/s)

## Measurements

### 1. RAM Bandwidth Plateau (from `membw.py`)
**Run this and fill in:**
```bash
python bench/membw.py
```
```
Plateau: __40.9__ GB/s  (expected ~30-40 GB/s on DDR4-3200 dual-channel)
```

### 2. llama-bench (Qwen3.5-4B UD-Q4_K_XL, -ngl 99, -fa 1)
| Test | Tokens/s |
|------|----------|
| Prefill (pp512) | 2,898.90 ± 259.97 |
| Decode (tg128) | 55.29 ± 0.11 |

### 3. Roofline Analysis
```bash
python bench/roofline.py --file-gb 2.7 --total-params-b 4.21 --active-params-b 4.21 --ram-bw <membw_plateau> --gpu-share 1.0 --measured 55.3
```
```
avg bits/weight ~ 5.13   active bytes per token ~ 2.70 GB
gpu_share=1.00  ceiling ~ 71.1 tok/s   measured 55.3 = 78% of ceiling
```

## Analysis

**Efficiency: 78% of theoretical ceiling**

The missing 22% is likely from:
1. **Kernel launch overhead** - each decode step launches multiple CUDA kernels
2. **KV cache reads/writes** - not accounted in the simple weight-only roofline model
3. **Clock throttling** - laptop GPU may not sustain peak clocks under continuous load
4. **Flash attention overhead** - tiling and softmax compute adds latency
5. **PCIe/CPU-GPU synchronization** - even with ngl=99, some coordination overhead exists

**Why doubling prompt length barely changes decode speed but hugely changes TTFT:**
Decode is memory-bound (read all active weights per token), so token generation rate is independent of prompt length. Prefill is compute-bound (matrix multiplies over the whole prompt), so TTFT scales linearly with prompt tokens.