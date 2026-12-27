# Day 2 Results: Model Anatomy & Memory Accounting

> **Status:** Pending clean measurement with `--load-mode none`, automated startup-log buffer parsing (`CUDA0`, `CPU`, and `KV` buffers), and explicit user-configurable RAM/VRAM safety reserves (addressing the opaque memory-budgeting failures documented in [`../docs/ecosystem-mapping.md`](../docs/ecosystem-mapping.md)).
>
> The earlier unverified draft has been archived at [`archive-mmap-baseline/day2-unverified.md`](./archive-mmap-baseline/day2-unverified.md). See [`../learnings/checkpoint-5.md`](../learnings/checkpoint-5.md) and [`../learnings/checkpoint-6.md`](../learnings/checkpoint-6.md) for the full audit and ecosystem pivot notes.
