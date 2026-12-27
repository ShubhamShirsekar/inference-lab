# Day 4 Results: MoE Offload and CPU Threads

> **Status:** Pending clean redo with `--load-mode none`, fine-grained `N_CPU_MOE ∈ {34, 33, 32, 31, 30}`, Windows WDDM Sysmem Fallback disabled, and P-core thread pinning (`taskset -c 0-7`).
>
> - **Archived `mmap`-polluted sweep & notes:** [`archive-mmap-baseline/day4-mmap-polluted.md`](./archive-mmap-baseline/day4-mmap-polluted.md) and [`archive-mmap-baseline/offload-1-mmap.csv`](./archive-mmap-baseline/offload-1-mmap.csv)
> - **Controlled-repeat proof of `mmap` thrashing (`9.59 → 0.89 tok/s`):** [`controlled-repeat-20261224-133335/`](./controlled-repeat-20261224-133335/)
> - **Full audit, physics ceiling & issue-driven gates:** [`../learnings/checkpoint-5.md`](../learnings/checkpoint-5.md) (`87.5 tok/s` theoretical, `18–32 tok/s` expected clean mainline) and [`../docs/ecosystem-mapping.md`](../docs/ecosystem-mapping.md) (preventing silent VRAM underutilization, WDDM spillover, and CPU fallbacks observed across `magnitude` and `colibri`).
