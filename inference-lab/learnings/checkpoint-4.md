# Checkpoint 4 - Day 4 MoE Offload and Threads

- **Date:** 2026-12-24
- **Session:** Day 4 sweep, roofline comparison, and Day 5 handoff

## Progress

- **Days 0-3:** Setup, measurements, and quantization results are documented. Q2_K remains the provisional serving quant; the standalone-Q4 vs comparison-run base-PPL discrepancy remains an open caveat.
- **Day 4:** Completed the Q2_K offload/thread sweep: 20 configurations, three requests per configuration. The fastest measured configuration was `--n-cpu-moe 40 -t 4`, at 9.59 decode tok/s, 6.876 s TTFT, and 82.22 prefill tok/s. This was one server run per configuration, not an independent sweep repeat.
- The decode chart and full sweep table are in [day4.md](../results/day4.md). The measured winner and settings are in [tuned.env](../configs/tuned.env).
- **Roofline:** Tensor-bucket analysis estimates 83.5% of active weight bytes are GPU-resident at `N=40`. The simple `roofline.py` model gives a 138.8 tok/s ceiling and 7% measured efficiency; a tensor-payload cross-check gives about 79.4 tok/s and 12.1%. See [day4.md](../results/day4.md) for assumptions and caveats.
- The Day 4 check-yourself question and answer are recorded in [day4.md](../results/day4.md). At the sweep's lowest tested `N=24`, VRAM was about 5.9/6.1 GB; the run did not establish the turning point below `N=24`.

## Current serving configuration

- Model: Q2_K XL
- `NGL=99`, `N_CPU_MOE=40`, `THREADS=4`
- Day 5's KV-cache grid is set to `--n-cpu-moe 40 -t 4`; other KV/context options remain to be tested.

## Next: Day 5

Run the KV-cache/context sweep in WSL after confirming `MODEL` resolves to the Q2_K GGUF and the active `configs/tuned.env` is the updated copy:

```bash
cd ~/inference-lab
source scripts/env.sh
source .venv/bin/activate
python bench/sweep.py bench/grids/kvcache.json --out results/kvcache.csv
```

The Windows project files were synced into `/root/inference-lab`; WSL-only model, build, virtualenv, and raw-log files remain local to WSL. The WSL tree is not a Git checkout, so use the Windows checkout for commits and pushes.
