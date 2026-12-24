# Day 4 Results: MoE Offload and CPU Threads

- **Model:** Flint v1.1 Q2_K XL
- **Sweep:** 20 configurations; three requests per configuration
- **Source data:** [offload-1.csv](./offload-1.csv)

## Decode speed by offload setting

![Decode speed versus CPU MoE layers, one line per thread count](./day4-offload-decode.png)

The fastest measured configuration was **`--n-cpu-moe 40`, `-t 4`**, at **9.59 tok/s**. It also had the lowest measured TTFT (6.876 s) and highest prefill rate (82.22 tok/s) in this sweep. This is the single sweep's winner; no independent repeat was run.

| CPU MoE layers (`N`) | 4 threads | 6 threads | 8 threads | 12 threads |
|---:|---:|---:|---:|---:|
| 40 | **9.59** | 3.87 | 1.07 | 0.58 |
| 36 | 1.10 | 1.48 | 1.35 | 0.69 |
| 32 | 1.67 | 1.43 | 1.79 | 0.89 |
| 28 | 1.70 | 2.00 | 2.46 | 1.02 |
| 24 | 2.33 | 1.84 | 2.72 | 4.97 |

Values are server-reported decode tokens per second. The GPU-memory column in the CSV is a point-in-time reading, not peak memory.

## Roofline comparison

For `N=40`, the model has 47 MoE layers: 40 keep their routed experts on CPU and 7 have routed experts on GPU. `gguf_summary.py` reports 256 experts per layer and 6 active experts per token. Using the Q2 tensor-byte buckets, the active tensor payload is approximately **1.4002 GiB per token**, of which **1.1694 GiB** is GPU-resident. The resulting GPU share of active bytes is **0.8352** (83.5%). This is not the fraction of total VRAM occupied.

The `roofline.py` run used the Q2 file size converted from 12.67 GiB to 13.60 GB, 39.79B total parameters, 2.5155B active parameters (from the tensor counts), 40.9 GB/s measured RAM bandwidth, 192 GB/s GPU bandwidth, and the 9.59 tok/s measured decode rate:

```bash
python bench/roofline.py --file-gb 13.60 --total-params-b 39.79 \
  --active-params-b 2.5155 --ram-bw 40.9 --gpu-share 0.835163 \
  --measured 9.59
```

The script estimates **138.8 tok/s** as the bandwidth ceiling and reports the measured result at **7% of that ceiling**. This is a coarse estimate because `roofline.py` applies the whole file's average bits-per-weight to active parameters, while this UD quant uses different precisions for different tensor groups.

As a tensor-payload cross-check, using the bucket-derived 1.4002 GiB active payload (1.503 GB), split into 1.256 GB GPU-resident and 0.248 GB CPU-resident bytes, gives a bandwidth ceiling of about **79.4 tok/s** and measured throughput of about **12.1%** of that ceiling. Both comparisons leave a substantial gap; the tensor-payload estimate better reflects the model's non-uniform tensor quantization.

## Check yourself

**Question:** Why does decode speed stop improving, or fall, when `--n-cpu-moe` gets too low?

Lowering `--n-cpu-moe` moves more routed-expert layers from CPU to GPU. This can improve decode while the GPU has room and taking expert work off the CPU helps. However, the expert weights for GPU-assigned layers occupy VRAM even when a particular expert is not active for the current token. The GPU also has to compute the active experts in those layers. Once VRAM, GPU bandwidth, or compute becomes the bottleneck, moving still more layers to the GPU can stop helping, reduce performance, or make the model fail to fit.

In this sweep, `N=24` used about 5.9 of 6.1 GB of VRAM, but decode did not show a consistent fall at the tested lower bound: it reached 2.72 tok/s with 8 threads and 4.97 tok/s with 12 threads. The results show that offload and thread count interact; they do not establish where performance would turn below `N=24`.
