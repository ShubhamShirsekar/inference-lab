#!/usr/bin/env python3
"""Hardware, paging, and startup-log telemetry gate for inference-lab.

Importable by bench/sweep.py and loadtest/loadtest.py, and runnable as a standalone
CLI inspector on any llama-server log file (and/or live WSL2/GPU hardware state).

Why this module exists (Checkpoint 5 & 6):
  1. Startup log auditing: catches silent mmap double-buffering warnings, verifies
     AVX2 + AVX_VNNI SIMD flags and CUDA offload, and reconciles CUDA0 / CPU / KV
     buffer sizes (requires `-lv 4` in llama.cpp build 756aea708+).
  2. Zero-paging hardware gate: reads `/proc/vmstat` (`pgpgin`, `pswpin`, `pswpout`)
     before and after inference so any run touching the SSD is automatically tagged
     `CONTAMINATED_PAGING`.
  3. GPU VRAM & P-state monitor: samples `nvidia-smi` during inference to catch
     idle-stuck GPUs (`P8` waiting on disk) and WDDM Sysmem spillover near the
     VRAM ceiling.

CLI usage:
  python bench/telemetry.py path/to/server.log
  python bench/telemetry.py path/to/server.log --json --strict
  python bench/telemetry.py --hw
  python bench/telemetry.py --check-model "$MODEL_Q2" --ram-reserve-gb 1.0 --vram-reserve-gb 0.25
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

NAN = float("nan")

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

# llama.cpp log line patterns (covers build 756aea708+ timestamped format and classic format)
WARN_LINE_RE = re.compile(
    r"(?:^\s*[\d.:]+\s+W\s+|^\s*W\s+|\bwarning\s*:|\bWARN\b)",
    re.IGNORECASE,
)
ERROR_LINE_RE = re.compile(
    r"(?:^\s*[\d.:]+\s+E\s+|^\s*E\s+|\berror\s*:|\bERROR\b|CUDA error|out of memory|failed to allocate)",
    re.IGNORECASE,
)
BENIGN_WARN_PATTERNS = (
    "no API key is set",
    "chat template supports preserving reasoning",
    "--cache-idle-slots requires --cache-ram",
)
MMAP_WARN_PATTERNS = (
    "mmap enabled",
    "consider using --load-mode none",
)

VERBOSITY_RE = re.compile(r"\bverbosity\s*=\s*(\d+)")
OFFLOAD_RE = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", re.IGNORECASE)
MODEL_BUF_RE = re.compile(r":\s*([A-Za-z0-9_.\-]+)\s+model\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB")
KV_BUF_RE = re.compile(r":\s*([A-Za-z0-9_.\-]+)\s+KV\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB")
COMPUTE_BUF_RE = re.compile(r":\s*([A-Za-z0-9_.\-]+)\s+compute\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB")
OUTPUT_BUF_RE = re.compile(r":\s*([A-Za-z0-9_.\-]+)\s+output\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB")
KV_SUMMARY_RE = re.compile(r"llama_kv_cache[^:]*:\s*size\s*=\s*([\d.]+)\s*MiB")
SYSTEM_INFO_RE = re.compile(r"system_info\s*:\s*(.+)")
SIMD_PAIR_RE = re.compile(r"\b([A-Za-z0-9_]+)\s*=\s*([01])\b")
CUDA_DEVICE_RE = re.compile(r"Device\s+\d+\s*:\s*(.+)")


# ---------------------------------------------------------------------------
# Summary statistics (median / min / max instead of hiding variance in a mean)
# ---------------------------------------------------------------------------

def clean_floats(values: Iterable[float]) -> list[float]:
    return [float(v) for v in values if v is not None and not math.isnan(float(v))]


def summarize_stats(values: Iterable[float]) -> dict[str, float]:
    """Return median, min, max, mean, and count for numeric samples (NaN-safe)."""
    xs = clean_floats(values)
    if not xs:
        return {"median": NAN, "min": NAN, "max": NAN, "mean": NAN, "n": 0}
    return {
        "median": statistics.median(xs),
        "min": min(xs),
        "max": max(xs),
        "mean": statistics.fmean(xs),
        "n": len(xs),
    }


def fmt_num(val: float, digits: int = 2) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "nan"
    return f"{val:.{digits}f}"


# ---------------------------------------------------------------------------
# 1. Startup log auditing
# ---------------------------------------------------------------------------

@dataclass
class LogAudit:
    status: str = "PASS"  # PASS | WARN | FAIL
    flags: list[str] = field(default_factory=list)
    verbosity: int | None = None
    avx2: bool | None = None
    avx_vnni: bool | None = None
    simd_flags: dict[str, int] = field(default_factory=dict)
    cuda_devices: list[str] = field(default_factory=list)
    offloaded_layers: int | None = None
    total_layers: int | None = None
    model_buffers_mib: dict[str, float] = field(default_factory=dict)
    kv_buffers_mib: dict[str, float] = field(default_factory=dict)
    compute_buffers_mib: dict[str, float] = field(default_factory=dict)
    output_buffers_mib: dict[str, float] = field(default_factory=dict)
    cuda0_model_mib: float = 0.0
    cuda0_kv_mib: float = 0.0
    cuda0_compute_mib: float = 0.0
    cuda0_total_mib: float = 0.0
    cpu_model_mib: float = 0.0
    cpu_mapped_mib: float = 0.0
    cpu_pinned_mib: float = 0.0
    cpu_compute_mib: float = 0.0
    cpu_total_mib: float = 0.0
    kv_total_mib: float = 0.0
    warnings: list[str] = field(default_factory=list)
    actionable_warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _strip_ansi(line: str) -> str:
    return ANSI_RE.sub("", line).rstrip("\r\n")


def _add_buf(bucket: dict[str, float], name: str, mib: float) -> None:
    bucket[name] = round(bucket.get(name, 0.0) + mib, 2)


def audit_server_log_text(text: str, require_cuda: bool = True) -> LogAudit:
    """Parse a llama-server log string and audit warnings, SIMD flags, and memory buffers."""
    audit = LogAudit()
    kv_summary_mib = 0.0
    mmap_warn_seen = False

    for raw_line in text.splitlines():
        line = _strip_ansi(raw_line)
        if not line.strip():
            continue

        # Verbosity
        m = VERBOSITY_RE.search(line)
        if m and audit.verbosity is None:
            audit.verbosity = int(m.group(1))

        # Errors & warnings (check error first so E lines aren't double-counted as W)
        if ERROR_LINE_RE.search(line):
            audit.errors.append(line.strip())
        elif WARN_LINE_RE.search(line):
            stripped = line.strip()
            audit.warnings.append(stripped)
            lower = stripped.lower()
            if any(p.lower() in lower for p in MMAP_WARN_PATTERNS):
                mmap_warn_seen = True
            if not any(p.lower() in lower for p in BENIGN_WARN_PATTERNS):
                audit.actionable_warnings.append(stripped)

        # SIMD flags from system_info (or CPU feature line)
        if "system_info" in line or ("CPU :" in line and "=" in line):
            sys_part = line
            ms = SYSTEM_INFO_RE.search(line)
            if ms:
                sys_part = ms.group(1)
            for key, val in SIMD_PAIR_RE.findall(sys_part):
                audit.simd_flags[key] = int(val)

        # CUDA devices
        md = CUDA_DEVICE_RE.search(line)
        if md:
            dev = md.group(1).strip()
            if dev not in audit.cuda_devices:
                audit.cuda_devices.append(dev)

        # Layer offload count
        mo = OFFLOAD_RE.search(line)
        if mo:
            audit.offloaded_layers = int(mo.group(1))
            audit.total_layers = int(mo.group(2))

        # Memory buffers (MiB)
        mb = MODEL_BUF_RE.search(line)
        if mb:
            _add_buf(audit.model_buffers_mib, mb.group(1), float(mb.group(2)))
        mk = KV_BUF_RE.search(line)
        if mk:
            _add_buf(audit.kv_buffers_mib, mk.group(1), float(mk.group(2)))
        mc = COMPUTE_BUF_RE.search(line)
        if mc:
            _add_buf(audit.compute_buffers_mib, mc.group(1), float(mc.group(2)))
        mout = OUTPUT_BUF_RE.search(line)
        if mout:
            _add_buf(audit.output_buffers_mib, mout.group(1), float(mout.group(2)))
        mks = KV_SUMMARY_RE.search(line)
        if mks:
            kv_summary_mib += float(mks.group(1))

    # Resolve SIMD booleans
    if "AVX2" in audit.simd_flags:
        audit.avx2 = bool(audit.simd_flags["AVX2"])
    if "AVX_VNNI" in audit.simd_flags:
        audit.avx_vnni = bool(audit.simd_flags["AVX_VNNI"])

    # Aggregate CUDA device vs Host/CPU RAM buffers in MiB.
    # Note: `CUDA_Host` is pinned (page-locked) system RAM used for fast PCIe DMA, NOT GPU VRAM.
    def is_gpu_buf(name: str) -> bool:
        u = name.upper()
        return u.startswith("CUDA") and "HOST" not in u

    def is_host_buf(name: str) -> bool:
        u = name.upper()
        return u.startswith("CPU") or "HOST" in u

    audit.cuda0_model_mib = round(
        sum(v for k, v in audit.model_buffers_mib.items() if is_gpu_buf(k)), 2
    )
    audit.cuda0_kv_mib = round(
        sum(v for k, v in audit.kv_buffers_mib.items() if is_gpu_buf(k)), 2
    )
    audit.cuda0_compute_mib = round(
        sum(v for k, v in audit.compute_buffers_mib.items() if is_gpu_buf(k)), 2
    )
    cuda0_output_mib = sum(
        v for k, v in audit.output_buffers_mib.items() if is_gpu_buf(k)
    )
    audit.cuda0_total_mib = round(
        audit.cuda0_model_mib + audit.cuda0_kv_mib + audit.cuda0_compute_mib + cuda0_output_mib, 2
    )

    audit.cpu_model_mib = round(
        sum(v for k, v in audit.model_buffers_mib.items() if is_host_buf(k)), 2
    )
    audit.cpu_mapped_mib = round(
        sum(v for k, v in audit.model_buffers_mib.items() if "MAPPED" in k.upper()), 2
    )
    audit.cpu_pinned_mib = round(
        sum(v for k, v in audit.model_buffers_mib.items() if "HOST" in k.upper()), 2
    )
    audit.cpu_compute_mib = round(
        sum(v for k, v in audit.compute_buffers_mib.items() if is_host_buf(k)), 2
    )
    cpu_kv_mib = sum(v for k, v in audit.kv_buffers_mib.items() if is_host_buf(k))
    cpu_output_mib = sum(v for k, v in audit.output_buffers_mib.items() if is_host_buf(k))
    audit.cpu_total_mib = round(
        audit.cpu_model_mib + cpu_kv_mib + audit.cpu_compute_mib + cpu_output_mib, 2
    )

    kv_from_bufs = sum(audit.kv_buffers_mib.values())
    audit.kv_total_mib = round(kv_from_bufs if kv_from_bufs > 0 else kv_summary_mib, 2)

    # Evaluate audit flags
    if audit.errors:
        audit.flags.append("SERVER_ERRORS")
    if mmap_warn_seen or audit.cpu_mapped_mib > 0:
        audit.flags.append("MMAP_ACTIVE")
    if (audit.verbosity is not None and audit.verbosity < 4) or (
        not audit.model_buffers_mib and not audit.simd_flags
    ):
        audit.flags.append("LOW_VERBOSITY_NO_BUFFERS")
    if audit.avx2 is False:
        audit.flags.append("NO_AVX2")
    if audit.avx_vnni is False:
        audit.flags.append("NO_AVX_VNNI")
    if require_cuda and audit.model_buffers_mib and audit.cuda0_model_mib <= 0:
        audit.flags.append("NO_CUDA_OFFLOAD")

    fail_flags = {"SERVER_ERRORS", "NO_CUDA_OFFLOAD", "MMAP_ACTIVE"}
    if any(f in fail_flags for f in audit.flags):
        audit.status = "FAIL"
    elif audit.flags or audit.actionable_warnings:
        audit.status = "WARN"
    else:
        audit.status = "PASS"

    return audit


def audit_server_log(log_path: str | Path, require_cuda: bool = True) -> LogAudit:
    path = Path(log_path)
    text = path.read_text(encoding="utf-8", errors="replace")
    return audit_server_log_text(text, require_cuda=require_cuda)


# ---------------------------------------------------------------------------
# 2. Linux /proc/vmstat zero-paging gate & /proc/meminfo headroom
# ---------------------------------------------------------------------------

@dataclass
class VmstatSnapshot:
    pgpgin_kb: int = 0      # Linux /proc/vmstat pgpgin is in KiB read from block devices
    pgpgout_kb: int = 0     # KiB written to block devices
    pswpin_pages: int = 0   # 4 KiB pages swapped in
    pswpout_pages: int = 0  # 4 KiB pages swapped out
    timestamp_s: float = 0.0
    ok: bool = True
    error: str = ""


@dataclass
class VmstatDelta:
    pgpgin_kb: int = 0
    pgpgout_kb: int = 0
    pswpin_pages: int = 0
    pswpout_pages: int = 0
    disk_read_mib: float = 0.0
    duration_s: float = 0.0


@dataclass
class PagingGateResult:
    passed: bool
    contaminated: bool
    flag: str               # CLEAN_ZERO_PAGING | CONTAMINATED_PAGING | VMSTAT_UNAVAILABLE
    pgpgin_kb: int
    disk_read_mib: float
    pswpin_pages: int
    pswpout_pages: int
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def read_vmstat(path: str | Path = "/proc/vmstat") -> VmstatSnapshot:
    """Read Linux paging & swap counters from /proc/vmstat."""
    snap = VmstatSnapshot(timestamp_s=time.monotonic())
    want = {"pgpgin", "pgpgout", "pswpin", "pswpout"}
    found: dict[str, int] = {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2 and parts[0] in want:
                    found[parts[0]] = int(parts[1])
                    if len(found) == len(want):
                        break
    except OSError as exc:
        snap.ok = False
        snap.error = str(exc)
        return snap

    snap.pgpgin_kb = found.get("pgpgin", 0)
    snap.pgpgout_kb = found.get("pgpgout", 0)
    snap.pswpin_pages = found.get("pswpin", 0)
    snap.pswpout_pages = found.get("pswpout", 0)
    return snap


def diff_vmstat(before: VmstatSnapshot, after: VmstatSnapshot) -> VmstatDelta:
    pgpgin = max(0, after.pgpgin_kb - before.pgpgin_kb)
    pgpgout = max(0, after.pgpgout_kb - before.pgpgout_kb)
    pswpin = max(0, after.pswpin_pages - before.pswpin_pages)
    pswpout = max(0, after.pswpout_pages - before.pswpout_pages)
    return VmstatDelta(
        pgpgin_kb=pgpgin,
        pgpgout_kb=pgpgout,
        pswpin_pages=pswpin,
        pswpout_pages=pswpout,
        disk_read_mib=round(pgpgin / 1024.0, 3),
        duration_s=round(max(0.0, after.timestamp_s - before.timestamp_s), 3),
    )


def evaluate_paging_gate(
    before: VmstatSnapshot,
    after: VmstatSnapshot,
    max_pgpgin_kb: int = 0,
    max_swap_pages: int = 0,
) -> PagingGateResult:
    """Verify zero disk reads and zero swap activity during inference.

    Any run with `pgpgin_kb > max_pgpgin_kb` or swap activity is flagged
    `CONTAMINATED_PAGING`.
    """
    if not before.ok or not after.ok:
        return PagingGateResult(
            passed=False,
            contaminated=False,
            flag="VMSTAT_UNAVAILABLE",
            pgpgin_kb=0,
            disk_read_mib=0.0,
            pswpin_pages=0,
            pswpout_pages=0,
            reason=before.error or after.error or "could not read /proc/vmstat",
        )

    delta = diff_vmstat(before, after)
    reasons = []
    if delta.pgpgin_kb > max_pgpgin_kb:
        reasons.append(f"pgpgin={delta.pgpgin_kb} KiB ({delta.disk_read_mib:.2f} MiB read from disk)")
    if delta.pswpin_pages > max_swap_pages:
        reasons.append(f"pswpin={delta.pswpin_pages} pages")
    if delta.pswpout_pages > max_swap_pages:
        reasons.append(f"pswpout={delta.pswpout_pages} pages")

    if reasons:
        return PagingGateResult(
            passed=False,
            contaminated=True,
            flag="CONTAMINATED_PAGING",
            pgpgin_kb=delta.pgpgin_kb,
            disk_read_mib=delta.disk_read_mib,
            pswpin_pages=delta.pswpin_pages,
            pswpout_pages=delta.pswpout_pages,
            reason="; ".join(reasons),
        )

    return PagingGateResult(
        passed=True,
        contaminated=False,
        flag="CLEAN_ZERO_PAGING",
        pgpgin_kb=delta.pgpgin_kb,
        disk_read_mib=delta.disk_read_mib,
        pswpin_pages=delta.pswpin_pages,
        pswpout_pages=delta.pswpout_pages,
        reason="zero disk reads and zero swap activity during measured inference",
    )


def read_meminfo(path: str | Path = "/proc/meminfo") -> dict[str, float]:
    """Read host/WSL2 RAM and swap metrics in MiB from /proc/meminfo."""
    want = {"MemTotal", "MemAvailable", "MemFree", "Cached", "SwapTotal", "SwapFree"}
    raw_kb: dict[str, int] = {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                if key in want:
                    parts = rest.split()
                    if parts:
                        raw_kb[key] = int(parts[0])
    except OSError:
        return {}
    return {
        "mem_total_mib": round(raw_kb.get("MemTotal", 0) / 1024.0, 1),
        "mem_available_mib": round(raw_kb.get("MemAvailable", 0) / 1024.0, 1),
        "mem_free_mib": round(raw_kb.get("MemFree", 0) / 1024.0, 1),
        "cached_mib": round(raw_kb.get("Cached", 0) / 1024.0, 1),
        "swap_total_mib": round(raw_kb.get("SwapTotal", 0) / 1024.0, 1),
        "swap_free_mib": round(raw_kb.get("SwapFree", 0) / 1024.0, 1),
        "swap_used_mib": round((raw_kb.get("SwapTotal", 0) - raw_kb.get("SwapFree", 0)) / 1024.0, 1),
    }


# ---------------------------------------------------------------------------
# 2b. Pre-launch GGUF memory fit gate (--load-mode none OOM protection)
# ---------------------------------------------------------------------------

SHARD_RE = re.compile(r"^(.*)-00001-of-(\d{5})\.gguf$", re.IGNORECASE)


def resolve_gguf_size_bytes(model_path: str | Path) -> tuple[int, int, str]:
    """Return (total_bytes, shard_count, error) for a single or multi-shard GGUF."""
    if not model_path:
        return 0, 0, "empty model path"
    p = Path(model_path)
    if not p.is_file():
        return 0, 0, f"model file not found: {model_path}"
    m = SHARD_RE.match(p.name)
    if not m:
        return p.stat().st_size, 1, ""
    prefix, count_s = m.group(1), m.group(2)
    n_shards = int(count_s)
    total = 0
    for idx in range(1, n_shards + 1):
        shard = p.parent / f"{prefix}-{idx:05d}-of-{n_shards:05d}.gguf"
        if not shard.is_file():
            return 0, idx - 1, f"missing GGUF shard: {shard}"
        total += shard.stat().st_size
    return total, n_shards, ""


@dataclass
class ModelFitResult:
    passed: bool
    status: str                 # PASS | WARN | FAIL
    flag: str                   # FIT_OK | TIGHT_FIT_PAGING_RISK | PREFLIGHT_OOM_BLOCKED | HARD_VM_OOM_BLOCKED | MODEL_NOT_FOUND
    hard_vm_oom: bool
    model_path: str
    shards: int
    model_mib: float
    model_gib: float
    usable_vram_mib: float
    usable_ram_mib: float
    usable_combined_mib: float
    usable_combined_gib: float
    max_virtual_mib: float
    headroom_mib: float
    ram_reserve_gb: float
    vram_reserve_gb: float
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def check_gguf_fit(
    model_path: str | Path,
    ram_reserve_gb: float = 1.0,
    vram_reserve_gb: float = 0.25,
    use_cuda: bool = True,
    context_overhead_mib: float = 1024.0,
) -> ModelFitResult:
    """Verify before launching llama-server (--load-mode none) that the GGUF fits in VRAM + RAM.

    Prevents large quants (e.g. 17-24 GiB GGUFs inside an 11 GB WSL2 VM + 6 GB GPU) from
    triggering Linux swap thrashing, WDDM Shared GPU Memory spillover, or whole-VM OOM crashes.
    """
    total_bytes, shards, err = resolve_gguf_size_bytes(model_path)
    if err:
        return ModelFitResult(
            passed=False,
            status="FAIL",
            flag="MODEL_NOT_FOUND",
            hard_vm_oom=False,
            model_path=str(model_path),
            shards=shards,
            model_mib=0.0,
            model_gib=0.0,
            usable_vram_mib=0.0,
            usable_ram_mib=0.0,
            usable_combined_mib=0.0,
            usable_combined_gib=0.0,
            max_virtual_mib=0.0,
            headroom_mib=0.0,
            ram_reserve_gb=ram_reserve_gb,
            vram_reserve_gb=vram_reserve_gb,
            reason=err,
        )

    model_mib = round(total_bytes / (1024.0 * 1024.0), 1)
    model_gib = round(total_bytes / (1024.0 ** 3), 2)

    mem = read_meminfo()
    mem_avail_mib = mem.get("mem_available_mib", 0.0)
    swap_free_mib = mem.get("swap_free_mib", 0.0)
    ram_res_mib = max(0.0, ram_reserve_gb * 1024.0)
    usable_ram_mib = round(max(0.0, mem_avail_mib - ram_res_mib), 1)

    gpu_free_mib = 0.0
    usable_vram_mib = 0.0
    if use_cuda:
        gpu = read_gpu_telemetry()
        if gpu.ok and not math.isnan(gpu.mem_total_mib) and not math.isnan(gpu.mem_used_mib):
            gpu_free_mib = max(0.0, gpu.mem_total_mib - gpu.mem_used_mib)
            vram_res_mib = max(0.0, vram_reserve_gb * 1024.0)
            usable_vram_mib = round(max(0.0, gpu_free_mib - vram_res_mib), 1)

    usable_combined_mib = round(usable_vram_mib + usable_ram_mib, 1)
    usable_combined_gib = round(usable_combined_mib / 1024.0, 2)
    max_virtual_mib = round(gpu_free_mib + mem_avail_mib + swap_free_mib, 1)
    headroom_mib = round(usable_combined_mib - model_mib, 1)

    # Hard ceiling: exceeds every free byte of VRAM + RAM + Swap -> guaranteed kernel/VM OOM crash
    if max_virtual_mib > 0 and model_mib > max_virtual_mib:
        deficit_gib = (model_mib - usable_combined_mib) / 1024.0
        vdef_gib = (model_mib - max_virtual_mib) / 1024.0
        return ModelFitResult(
            passed=False,
            status="FAIL",
            flag="HARD_VM_OOM_BLOCKED",
            hard_vm_oom=True,
            model_path=str(model_path),
            shards=shards,
            model_mib=model_mib,
            model_gib=model_gib,
            usable_vram_mib=usable_vram_mib,
            usable_ram_mib=usable_ram_mib,
            usable_combined_mib=usable_combined_mib,
            usable_combined_gib=usable_combined_gib,
            max_virtual_mib=max_virtual_mib,
            headroom_mib=headroom_mib,
            ram_reserve_gb=ram_reserve_gb,
            vram_reserve_gb=vram_reserve_gb,
            reason=(
                f"model {model_gib:.2f} GiB ({model_mib:.0f} MiB) exceeds usable VRAM+RAM budget "
                f"{usable_combined_gib:.2f} GiB by {deficit_gib:.2f} GiB AND exceeds total free "
                f"VRAM+RAM+Swap ({max_virtual_mib / 1024.0:.2f} GiB) by {vdef_gib:.2f} GiB"
            ),
        )

    # Soft physical ceiling: exceeds usable VRAM + usable RAM after configured safety reserves
    if usable_combined_mib > 0 and model_mib > usable_combined_mib:
        deficit_gib = (model_mib - usable_combined_mib) / 1024.0
        return ModelFitResult(
            passed=False,
            status="FAIL",
            flag="PREFLIGHT_OOM_BLOCKED",
            hard_vm_oom=False,
            model_path=str(model_path),
            shards=shards,
            model_mib=model_mib,
            model_gib=model_gib,
            usable_vram_mib=usable_vram_mib,
            usable_ram_mib=usable_ram_mib,
            usable_combined_mib=usable_combined_mib,
            usable_combined_gib=usable_combined_gib,
            max_virtual_mib=max_virtual_mib,
            headroom_mib=headroom_mib,
            ram_reserve_gb=ram_reserve_gb,
            vram_reserve_gb=vram_reserve_gb,
            reason=(
                f"model {model_gib:.2f} GiB ({model_mib:.0f} MiB) exceeds usable VRAM+RAM budget "
                f"{usable_combined_gib:.2f} GiB ({usable_vram_mib:.0f} MiB VRAM + {usable_ram_mib:.0f} MiB RAM "
                f"after reserves) by {deficit_gib:.2f} GiB"
            ),
        )

    # Borderline fit: model weights fit, but < context_overhead_mib (~1 GiB) remains for CUDA context + KV + compute
    if headroom_mib < context_overhead_mib:
        return ModelFitResult(
            passed=True,
            status="WARN",
            flag="TIGHT_FIT_PAGING_RISK",
            hard_vm_oom=False,
            model_path=str(model_path),
            shards=shards,
            model_mib=model_mib,
            model_gib=model_gib,
            usable_vram_mib=usable_vram_mib,
            usable_ram_mib=usable_ram_mib,
            usable_combined_mib=usable_combined_mib,
            usable_combined_gib=usable_combined_gib,
            max_virtual_mib=max_virtual_mib,
            headroom_mib=headroom_mib,
            ram_reserve_gb=ram_reserve_gb,
            vram_reserve_gb=vram_reserve_gb,
            reason=(
                f"model {model_gib:.2f} GiB fits inside {usable_combined_gib:.2f} GiB usable VRAM+RAM, "
                f"but only {headroom_mib:.0f} MiB remains for CUDA context + KV + compute buffers (minor swap risk)"
            ),
        )

    return ModelFitResult(
        passed=True,
        status="PASS",
        flag="FIT_OK",
        hard_vm_oom=False,
        model_path=str(model_path),
        shards=shards,
        model_mib=model_mib,
        model_gib=model_gib,
        usable_vram_mib=usable_vram_mib,
        usable_ram_mib=usable_ram_mib,
        usable_combined_mib=usable_combined_mib,
        usable_combined_gib=usable_combined_gib,
        max_virtual_mib=max_virtual_mib,
        headroom_mib=headroom_mib,
        ram_reserve_gb=ram_reserve_gb,
        vram_reserve_gb=vram_reserve_gb,
        reason=(
            f"model {model_gib:.2f} GiB fits cleanly inside {usable_combined_gib:.2f} GiB usable VRAM+RAM "
            f"with {headroom_mib:.0f} MiB ({headroom_mib / 1024.0:.2f} GiB) headroom for context & compute"
        ),
    )


def format_fit_report(fit: ModelFitResult) -> str:
    lines = [f"=== Pre-Launch GGUF Fit Check: {Path(fit.model_path).name or fit.model_path} ==="]
    lines.append(f"Verdict     : {fit.status}  (flag: {fit.flag})")
    lines.append(f"Model Size  : {fit.model_gib:.2f} GiB ({fit.model_mib:.1f} MiB across {fit.shards} file(s))")
    lines.append(
        f"Usable Cap  : {fit.usable_combined_gib:.2f} GiB ({fit.usable_combined_mib:.0f} MiB = "
        f"{fit.usable_vram_mib:.0f} MiB VRAM + {fit.usable_ram_mib:.0f} MiB RAM after "
        f"reserves {fit.vram_reserve_gb:.2f}G VRAM / {fit.ram_reserve_gb:.2f}G RAM)"
    )
    lines.append(
        f"Headroom    : {fit.headroom_mib:+.1f} MiB ({fit.headroom_mib / 1024.0:+.2f} GiB)  |  "
        f"Max Virtual (VRAM+RAM+Swap): {fit.max_virtual_mib / 1024.0:.2f} GiB"
    )
    lines.append(f"Detail      : {fit.reason}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. GPU VRAM & P-state telemetry (`nvidia-smi`)
# ---------------------------------------------------------------------------

GPU_QUERY_FIELDS = (
    "name,pstate,memory.used,memory.total,utilization.gpu,utilization.memory,"
    "temperature.gpu,power.draw,clocks.current.sm,clocks.current.memory"
)


@dataclass
class GpuSnapshot:
    ok: bool = False
    name: str = ""
    pstate: str = ""
    mem_used_mib: float = NAN
    mem_total_mib: float = NAN
    util_gpu_pct: float = NAN
    util_mem_pct: float = NAN
    temp_c: float = NAN
    power_w: float = NAN
    sm_clock_mhz: float = NAN
    mem_clock_mhz: float = NAN
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _to_float(token: str) -> float:
    tok = token.strip()
    if not tok or tok in ("[N/A]", "N/A", "[Not Supported]"):
        return NAN
    try:
        return float(tok)
    except ValueError:
        return NAN


def read_gpu_telemetry(timeout_s: float = 5.0) -> GpuSnapshot:
    """Query a single GPU VRAM, P-state, utilization, thermal, and clock snapshot."""
    snap = GpuSnapshot()
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={GPU_QUERY_FIELDS}", "--format=csv,noheader,nounits"],
            text=True,
            timeout=timeout_s,
            stderr=subprocess.STDOUT,
        )
    except Exception as exc:  # noqa: BLE001
        snap.error = str(exc)
        return snap

    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if not lines:
        snap.error = "empty nvidia-smi output"
        return snap

    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < 10:
        snap.error = f"unexpected nvidia-smi format: {lines[0][:120]}"
        return snap

    snap.ok = True
    snap.name = parts[0]
    snap.pstate = parts[1]
    snap.mem_used_mib = _to_float(parts[2])
    snap.mem_total_mib = _to_float(parts[3])
    snap.util_gpu_pct = _to_float(parts[4])
    snap.util_mem_pct = _to_float(parts[5])
    snap.temp_c = _to_float(parts[6])
    snap.power_w = _to_float(parts[7])
    snap.sm_clock_mhz = _to_float(parts[8])
    snap.mem_clock_mhz = _to_float(parts[9])
    return snap


@dataclass
class GpuSummary:
    samples: int = 0
    name: str = ""
    mem_peak_mib: float = NAN
    mem_min_mib: float = NAN
    mem_total_mib: float = NAN
    pstate_active: str = ""
    pstate_counts: dict[str, int] = field(default_factory=dict)
    util_gpu_med_pct: float = NAN
    util_gpu_max_pct: float = NAN
    temp_max_c: float = NAN
    power_max_w: float = NAN
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def summarize_gpu_samples(
    samples: Sequence[GpuSnapshot],
    vram_reserve_mib: float = 256.0,
) -> GpuSummary:
    """Aggregate GPU snapshots taken during inference and flag anomalies."""
    ok = [s for s in samples if s.ok]
    if not ok:
        return GpuSummary(flags=["GPU_UNAVAILABLE"])

    mems = clean_floats(s.mem_used_mib for s in ok)
    totals = clean_floats(s.mem_total_mib for s in ok)
    utils = clean_floats(s.util_gpu_pct for s in ok)
    temps = clean_floats(s.temp_c for s in ok)
    powers = clean_floats(s.power_w for s in ok)
    pcounts = Counter(s.pstate for s in ok if s.pstate)

    # Best active P-state (lowest number = highest performance: P0 > P2 > P3 > P5 > P8)
    def pstate_rank(ps: str) -> tuple[int, str]:
        m = re.match(r"P(\d+)", ps)
        return (int(m.group(1)), ps) if m else (99, ps)

    best_pstate = min(pcounts, key=pstate_rank) if pcounts else ""
    mem_peak = max(mems) if mems else NAN
    mem_min = min(mems) if mems else NAN
    mem_total = max(totals) if totals else NAN
    util_med = statistics.median(utils) if utils else NAN
    util_max = max(utils) if utils else NAN

    flags: list[str] = []
    if not math.isnan(mem_peak) and not math.isnan(mem_total):
        if mem_peak >= (mem_total - vram_reserve_mib):
            flags.append("VRAM_NEAR_CEILING_SYSMEM_RISK")
    p8_ratio = pcounts.get("P8", 0) / len(ok)
    if len(ok) >= 2 and p8_ratio >= 0.5 and (math.isnan(util_med) or util_med < 10.0):
        flags.append("GPU_IDLE_P8")

    return GpuSummary(
        samples=len(ok),
        name=ok[0].name,
        mem_peak_mib=round(mem_peak, 1) if not math.isnan(mem_peak) else NAN,
        mem_min_mib=round(mem_min, 1) if not math.isnan(mem_min) else NAN,
        mem_total_mib=round(mem_total, 1) if not math.isnan(mem_total) else NAN,
        pstate_active=best_pstate,
        pstate_counts=dict(sorted(pcounts.items(), key=lambda kv: pstate_rank(kv[0]))),
        util_gpu_med_pct=round(util_med, 1) if not math.isnan(util_med) else NAN,
        util_gpu_max_pct=round(util_max, 1) if not math.isnan(util_max) else NAN,
        temp_max_c=round(max(temps), 1) if temps else NAN,
        power_max_w=round(max(powers), 1) if powers else NAN,
        flags=flags,
    )


class GpuSampler:
    """Background nvidia-smi poller capturing active VRAM and P-states during inference."""

    def __init__(self, interval_s: float = 0.5, vram_reserve_mib: float = 256.0):
        self.interval_s = interval_s
        self.vram_reserve_mib = vram_reserve_mib
        self.samples: list[GpuSnapshot] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            self.samples.append(read_gpu_telemetry())
            self._stop.wait(self.interval_s)

    def start(self) -> "GpuSampler":
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> GpuSummary:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if not self.samples:
            self.samples.append(read_gpu_telemetry())
        return summarize_gpu_samples(self.samples, vram_reserve_mib=self.vram_reserve_mib)

    def __enter__(self) -> "GpuSampler":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


# ---------------------------------------------------------------------------
# 4. Human-readable CLI formatter & entry point
# ---------------------------------------------------------------------------

def format_audit_report(audit: LogAudit, source_label: str = "") -> str:
    lines: list[str] = []
    hdr = f"=== Startup Log Audit: {source_label} ===" if source_label else "=== Startup Log Audit ==="
    lines.append(hdr)
    flag_str = ", ".join(audit.flags) if audit.flags else "none"
    lines.append(f"Verdict     : {audit.status}  (flags: {flag_str})")
    lines.append(f"Verbosity   : {audit.verbosity if audit.verbosity is not None else 'unknown'}"
                 + ("  [tip: pass -lv 4 to log buffer sizes & SIMD flags]"
                    if "LOW_VERBOSITY_NO_BUFFERS" in audit.flags else ""))

    avx2_s = "YES" if audit.avx2 else ("NO" if audit.avx2 is False else "not logged")
    vnni_s = "YES" if audit.avx_vnni else ("NO" if audit.avx_vnni is False else "not logged")
    lines.append(f"SIMD Flags  : AVX2={avx2_s} | AVX_VNNI={vnni_s}")
    if audit.cuda_devices:
        lines.append(f"CUDA Device : {'; '.join(audit.cuda_devices)}")
    if audit.offloaded_layers is not None:
        lines.append(f"GPU Offload : {audit.offloaded_layers}/{audit.total_layers} layers")

    lines.append("Buffers MiB :")
    lines.append(
        f"  CUDA0 -> model={audit.cuda0_model_mib:.2f}  kv={audit.cuda0_kv_mib:.2f}  "
        f"compute={audit.cuda0_compute_mib:.2f}  total={audit.cuda0_total_mib:.2f} MiB"
    )
    lines.append(
        f"  Host  -> model={audit.cpu_model_mib:.2f}  pinned(CUDA_Host)={audit.cpu_pinned_mib:.2f}  "
        f"mapped={audit.cpu_mapped_mib:.2f}  compute={audit.cpu_compute_mib:.2f}  total={audit.cpu_total_mib:.2f} MiB"
    )
    lines.append(f"  KV    -> total={audit.kv_total_mib:.2f} MiB  (per-backend: {audit.kv_buffers_mib or '{}'})")
    if audit.model_buffers_mib:
        lines.append(f"  Model breakdown: {audit.model_buffers_mib}")

    lines.append(f"Warnings    : {len(audit.warnings)} total ({len(audit.actionable_warnings)} actionable)")
    for w in audit.warnings:
        tag = "[WARN]" if w in audit.actionable_warnings else "[info-warn]"
        lines.append(f"  {tag} {w}")

    lines.append(f"Errors      : {len(audit.errors)}")
    for e in audit.errors:
        lines.append(f"  [ERROR] {e}")

    return "\n".join(lines)


def format_hw_report(ram_reserve_gb: float = 1.0, vram_reserve_gb: float = 0.25) -> str:
    vm = read_vmstat()
    mem = read_meminfo()
    gpu = read_gpu_telemetry()
    lines = ["=== Live Hardware Telemetry ==="]
    if mem:
        avail_gb = mem["mem_available_mib"] / 1024.0
        usable_gb = max(0.0, avail_gb - ram_reserve_gb)
        lines.append(
            f"WSL2 RAM    : total={mem['mem_total_mib']:.0f} MiB | avail={mem['mem_available_mib']:.0f} MiB "
            f"({avail_gb:.2f} GiB) | cached={mem['cached_mib']:.0f} MiB | "
            f"swap_used={mem['swap_used_mib']:.0f}/{mem['swap_total_mib']:.0f} MiB"
        )
        lines.append(
            f"RAM Budget  : usable={usable_gb:.2f} GiB after --ram-reserve-gb {ram_reserve_gb:.2f}"
        )
    if vm.ok:
        lines.append(
            f"/proc/vmstat: pgpgin={vm.pgpgin_kb} KiB | pgpgout={vm.pgpgout_kb} KiB | "
            f"pswpin={vm.pswpin_pages} | pswpout={vm.pswpout_pages}"
        )
    else:
        lines.append(f"/proc/vmstat: UNAVAILABLE ({vm.error})")

    if gpu.ok:
        free_mib = gpu.mem_total_mib - gpu.mem_used_mib
        vram_res_mib = vram_reserve_gb * 1024.0
        headroom_flag = " [VRAM_NEAR_CEILING_SYSMEM_RISK]" if free_mib <= vram_res_mib else ""
        lines.append(
            f"GPU         : {gpu.name} | pstate={gpu.pstate} | "
            f"VRAM={gpu.mem_used_mib:.0f}/{gpu.mem_total_mib:.0f} MiB (free={free_mib:.0f} MiB){headroom_flag}"
        )
        lines.append(
            f"GPU Active  : util={fmt_num(gpu.util_gpu_pct, 0)}% | mem_util={fmt_num(gpu.util_mem_pct, 0)}% | "
            f"temp={fmt_num(gpu.temp_c, 0)}C | power={fmt_num(gpu.power_w, 1)}W | "
            f"clocks={fmt_num(gpu.sm_clock_mhz, 0)}/{fmt_num(gpu.mem_clock_mhz, 0)} MHz"
        )
    else:
        lines.append(f"GPU         : UNAVAILABLE ({gpu.error})")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Inspect llama-server startup logs and/or live WSL2/GPU telemetry."
    )
    ap.add_argument("log_file", nargs="?", help="Path to a llama-server log file to audit")
    ap.add_argument("--hw", action="store_true", help="Print live /proc/vmstat, RAM, and GPU telemetry")
    ap.add_argument(
        "--check-model",
        metavar="GGUF_PATH",
        help="Pre-launch GGUF size vs. live usable VRAM+RAM fit check for --load-mode none",
    )
    ap.add_argument("--ram-reserve-gb", type=float, default=1.0, help="RAM safety reserve for --hw / --check-model")
    ap.add_argument("--vram-reserve-gb", type=float, default=0.25, help="VRAM safety reserve for --hw / --check-model")
    ap.add_argument("--no-require-cuda", action="store_true", help="Do not require CUDA0 offload / GPU VRAM")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if log audit or fit check fails")
    args = ap.parse_args(argv)

    if not args.log_file and not args.hw and not args.check_model:
        ap.error("provide a log_file, --check-model GGUF_PATH, and/or --hw")

    payload: dict = {}
    exit_code = 0

    if args.log_file:
        audit = audit_server_log(args.log_file, require_cuda=not args.no_require_cuda)
        payload["log_audit"] = audit.to_dict()
        if args.strict and audit.status == "FAIL":
            exit_code = 1
        if not args.as_json:
            print(format_audit_report(audit, source_label=args.log_file))

    if args.check_model:
        fit = check_gguf_fit(
            args.check_model,
            ram_reserve_gb=args.ram_reserve_gb,
            vram_reserve_gb=args.vram_reserve_gb,
            use_cuda=not args.no_require_cuda,
        )
        payload["model_fit"] = fit.to_dict()
        if not fit.passed:
            exit_code = 1
        if not args.as_json:
            if args.log_file:
                print()
            print(format_fit_report(fit))

    if args.hw:
        vm = read_vmstat()
        mem = read_meminfo()
        gpu = read_gpu_telemetry()
        payload["hardware"] = {
            "vmstat": asdict(vm),
            "meminfo": mem,
            "gpu": gpu.to_dict(),
            "ram_reserve_gb": args.ram_reserve_gb,
            "vram_reserve_gb": args.vram_reserve_gb,
        }
        if not args.as_json:
            if args.log_file or args.check_model:
                print()
            print(format_hw_report(args.ram_reserve_gb, args.vram_reserve_gb))

    if args.as_json:
        print(json.dumps(payload, indent=2))

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
