#!/usr/bin/env python3
"""Grid-sweep llama-server flags with hardware telemetry, zero-paging gate, and log auditing.

usage: python bench/sweep.py bench/grids/offload.json --out results/offload.csv
Needs env vars used inside the grid file (e.g. MODEL, LAB): `source scripts/env.sh` first.
A grid value of "__omit__" drops the flag for that combo; null means flag-only (no value).

Safety guarantees (Checkpoint 5 & 6):
  - Enforces `--load-mode none` by default (prevents WSL2 mmap page-cache thrashing).
  - Enforces `-lv 4` unless a verbosity flag is already set (captures buffer sizes & SIMD).
  - Supports P-core pinning via `taskset -c 0-7` (`--cpu-affinity` or grid `"cpu_affinity"`).
  - Measures `/proc/vmstat` around timed repeats and flags `CONTAMINATED_PAGING` if disk is read.
  - Records median, min, and max across repeats instead of hiding variance inside a mean.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import itertools
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aiohttp  # noqa: E402
from client import NAN, calibrate, make_prompt, one_request, wait_ready  # noqa: E402
from telemetry import (  # noqa: E402
    GpuSampler,
    audit_server_log,
    check_gguf_fit,
    evaluate_paging_gate,
    format_fit_report,
    read_gpu_telemetry,
    read_vmstat,
    summarize_stats,
)

FIELDS = [
    "idx",
    "config",
    "cpu_affinity",
    "ok",
    "load_s",
    "paging_flag",
    "pgpgin_kb",
    "pswpin",
    "pswpout",
    "gpu_mem_peak_mb",
    "gpu_pstate_active",
    "gpu_util_med_pct",
    "gpu_flags",
    "ttft_med_s",
    "ttft_min_s",
    "ttft_max_s",
    "prefill_med_tps",
    "prefill_min_tps",
    "prefill_max_tps",
    "decode_srv_med_tps",
    "decode_srv_min_tps",
    "decode_srv_max_tps",
    "decode_cli_med_tps",
    "decode_cli_min_tps",
    "decode_cli_max_tps",
    "cuda0_model_mib",
    "cpu_model_mib",
    "kv_buf_mib",
    "avx2",
    "avx_vnni",
    "log_warns",
    "log_errors",
    "audit_status",
    "audit_flags",
    "error",
]


def _r(val: float, digits: int = 2) -> float | str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return NAN
    return round(val, digits)


def combo_to_args(combo: dict) -> list[str]:
    args: list[str] = []
    for k, v in combo.items():
        if v == "__omit__":
            continue
        args.append(k)
        if v is not None:
            args.append(str(v))
    return args


def expand(grid: dict):
    keys = list(grid)
    for vals in itertools.product(*(grid[k] for k in keys)):
        combo = dict(zip(keys, vals))
        yield combo, combo_to_args(combo)


def expand_spec(g: dict):
    """Yield (combo_dict, cli_args) from either an explicit `combos` list or Cartesian `grid`."""
    if "combos" in g:
        for combo in g["combos"]:
            yield combo, combo_to_args(combo)
        return
    yield from expand(g["grid"])


def extract_flag_value(args: list[str], names: tuple[str, ...]) -> str | None:
    """Return the last value assigned to any CLI flag in `names` (supports `-m val` and `--flag=val`)."""
    val: str | None = None
    prefixes = tuple(f"{n}=" for n in names)
    for i, tok in enumerate(args):
        if tok in names and i + 1 < len(args):
            val = args[i + 1]
        elif tok.startswith(prefixes):
            val = tok.split("=", 1)[1]
    return val


def enforce_server_flags(
    base_args: list[str],
    extra_args: list[str],
    allow_mmap: bool = False,
) -> list[str]:
    """Ensure `--load-mode none` and trace verbosity (`-lv 4`) are active."""
    combined = [*base_args, *extra_args]
    load_mode_val = None
    for i, tok in enumerate(combined):
        if tok in ("--load-mode", "-lm") and i + 1 < len(combined):
            load_mode_val = combined[i + 1]
        elif tok.startswith("--load-mode="):
            load_mode_val = tok.split("=", 1)[1]

    if load_mode_val is not None and load_mode_val != "none" and not allow_mmap:
        raise SystemExit(
            f"Refusing --load-mode {load_mode_val!r}: mmap double-buffers CPU+GPU weights in WSL2 "
            f"and causes SSD thrashing. Use --load-mode none (or pass --allow-mmap to override)."
        )

    injected: list[str] = []
    if load_mode_val is None:
        injected.extend(["--load-mode", "none"])

    has_verbosity = any(
        tok in ("-lv", "--verbosity", "--log-verbosity", "-v", "--verbose", "--log-verbose")
        or tok.startswith(("--verbosity=", "--log-verbosity="))
        for tok in combined
    )
    if not has_verbosity:
        injected.extend(["-lv", "4"])

    return [*base_args, *injected, *extra_args]


def wrap_cpu_affinity(cmd: list[str], cpu_affinity: str) -> tuple[list[str], str]:
    """Prefix command with `taskset -c <list>` when P-core pinning is enabled."""
    if not cpu_affinity or cpu_affinity.lower() in ("none", "off", "all"):
        return cmd, "none"
    taskset_bin = shutil.which("taskset")
    if not taskset_bin:
        print("WARN: taskset not found on PATH; running without CPU affinity pinning", flush=True)
        return cmd, "unavailable"
    return [taskset_bin, "-c", cpu_affinity, *cmd], cpu_affinity


async def probe_with_telemetry(
    base_url: str,
    p: dict,
    vram_reserve_mib: float,
    max_pgpgin_kb: int,
):
    """Run warm-up, then bracket timed repeats with /proc/vmstat + nvidia-smi sampling."""
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
        tpw = await calibrate(s, base_url)
        rng = random.Random(0)
        # Warm-up: compiles CUDA graphs & stabilizes resident pages before the paging gate starts
        await one_request(s, base_url, make_prompt(32, tpw, rng), 32)
        # Prime nvidia-smi binary in OS cache before taking vmstat_before so polling causes 0 pgpgin
        read_gpu_telemetry()

        vm_before = read_vmstat()
        sampler = GpuSampler(interval_s=0.5, vram_reserve_mib=vram_reserve_mib).start()
        try:
            rs = [
                await one_request(s, base_url, make_prompt(p["prompt_tokens"], tpw, rng), p["gen_tokens"])
                for _ in range(p["repeats"])
            ]
        finally:
            gpu_summary = sampler.stop()
            vm_after = read_vmstat()

        paging = evaluate_paging_gate(vm_before, vm_after, max_pgpgin_kb=max_pgpgin_kb)
        return rs, paging, gpu_summary


def stop(proc: subprocess.Popen):
    if proc.poll() is None:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    time.sleep(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid_file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--load-timeout", type=int, default=1500)
    ap.add_argument(
        "--cpu-affinity",
        default=None,
        help="CPU list for taskset (default: grid 'cpu_affinity' or '0-7' for P-cores; 'none' disables)",
    )
    ap.add_argument(
        "--ram-reserve-gb",
        type=float,
        default=1.0,
        help="Host/WSL2 RAM safety reserve in GiB for pre-launch GGUF fit gate",
    )
    ap.add_argument(
        "--vram-reserve-gb",
        type=float,
        default=0.25,
        help="VRAM safety reserve in GiB below total VRAM for Sysmem spillover & pre-launch fit gate",
    )
    ap.add_argument(
        "--max-pgpgin-kb",
        type=int,
        default=0,
        help="Maximum allowed /proc/vmstat pgpgin KiB during repeats before flagging CONTAMINATED_PAGING",
    )
    ap.add_argument(
        "--allow-mmap",
        action="store_true",
        help="Override the --load-mode none guard (only for intentional mmap reproduction)",
    )
    ap.add_argument(
        "--allow-oom",
        action="store_true",
        help="Override soft pre-launch RAM+VRAM reserve gate (hard VM+Swap OOM is still blocked)",
    )
    a = ap.parse_args()

    g = json.loads(os.path.expandvars(Path(a.grid_file).read_text()))
    if not Path(g["server_bin"]).is_file():
        raise SystemExit(
            f"server_bin not found: {g['server_bin']!r}. Run `source scripts/env.sh` first."
        )
    affinity_req = a.cpu_affinity if a.cpu_affinity is not None else str(g.get("cpu_affinity", "0-7"))
    vram_reserve_mib = a.vram_reserve_gb * 1024.0
    base_url = f"http://127.0.0.1:{a.port}"

    lab_root = Path(__file__).resolve().parent.parent
    out = Path(a.out)
    if not out.is_absolute():
        out = lab_root / out
    out.parent.mkdir(parents=True, exist_ok=True)
    logdir = out.parent / "server_logs"
    logdir.mkdir(exist_ok=True)
    new = not out.exists()

    with out.open("a", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        if new:
            w.writeheader()
        for idx, (combo, extra) in enumerate(expand_spec(g)):
            server_args = enforce_server_flags(g["base_args"], extra, allow_mmap=a.allow_mmap)
            raw_cmd = [g["server_bin"], *server_args, "--host", "127.0.0.1", "--port", str(a.port)]
            cmd, used_affinity = wrap_cpu_affinity(raw_cmd, affinity_req)

            print(f"[{idx}] affinity={used_affinity} {json.dumps(combo)}", flush=True)
            row = {
                "idx": idx,
                "config": json.dumps(combo),
                "cpu_affinity": used_affinity,
                "ok": False,
                "error": "",
            }
            log_path = logdir / f"{out.stem}_{idx}.log"

            # Pre-launch GGUF memory fit gate: block OOM bombs before spawning llama-server
            model_arg = extract_flag_value(server_args, ("-m", "--model"))
            load_mode_arg = extract_flag_value(server_args, ("--load-mode", "-lm")) or "none"
            ngl_arg = extract_flag_value(server_args, ("-ngl", "--n-gpu-layers"))
            use_cuda = ngl_arg != "0"
            if model_arg and load_mode_arg == "none":
                fit = check_gguf_fit(
                    model_arg,
                    ram_reserve_gb=a.ram_reserve_gb,
                    vram_reserve_gb=a.vram_reserve_gb,
                    use_cuda=use_cuda,
                )
                if fit.hard_vm_oom or (not fit.passed and not a.allow_oom):
                    log_path.write_text(format_fit_report(fit) + "\n", encoding="utf-8")
                    row["load_s"] = 0.0
                    row["paging_flag"] = fit.flag
                    row["audit_status"] = "FAIL"
                    row["audit_flags"] = fit.flag
                    row["error"] = f"{fit.flag}: {fit.reason}"
                    w.writerow(row)
                    fh.flush()
                    print(f"    -> BLOCKED ({fit.flag}): {fit.reason}", flush=True)
                    continue
                if fit.status == "WARN":
                    print(f"    [preflight-warn] {fit.flag}: {fit.reason}", flush=True)

            logf = open(log_path, "w")
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
            t0 = time.time()
            try:
                if not wait_ready(base_url, a.load_timeout, proc):
                    row["error"] = "server failed to start (OOM? bad flag?) see log"
                else:
                    row["load_s"] = round(time.time() - t0, 1)
                    rs, paging, gpu = asyncio.run(
                        probe_with_telemetry(base_url, g["probe"], vram_reserve_mib, a.max_pgpgin_kb)
                    )
                    ok = [r for r in rs if r.ok]
                    row["ok"] = bool(ok) and not paging.contaminated

                    row["paging_flag"] = paging.flag
                    row["pgpgin_kb"] = paging.pgpgin_kb
                    row["pswpin"] = paging.pswpin_pages
                    row["pswpout"] = paging.pswpout_pages

                    row["gpu_mem_peak_mb"] = _r(gpu.mem_peak_mib, 1)
                    row["gpu_pstate_active"] = gpu.pstate_active
                    row["gpu_util_med_pct"] = _r(gpu.util_gpu_med_pct, 1)
                    row["gpu_flags"] = ";".join(gpu.flags)

                    ttft = summarize_stats([r.ttft_s for r in ok])
                    prefill = summarize_stats([r.srv_prefill_tps for r in ok])
                    dec_srv = summarize_stats([r.srv_decode_tps for r in ok])
                    dec_cli = summarize_stats([r.decode_tps for r in ok])

                    row["ttft_med_s"] = _r(ttft["median"], 3)
                    row["ttft_min_s"] = _r(ttft["min"], 3)
                    row["ttft_max_s"] = _r(ttft["max"], 3)
                    row["prefill_med_tps"] = _r(prefill["median"], 2)
                    row["prefill_min_tps"] = _r(prefill["min"], 2)
                    row["prefill_max_tps"] = _r(prefill["max"], 2)
                    row["decode_srv_med_tps"] = _r(dec_srv["median"], 2)
                    row["decode_srv_min_tps"] = _r(dec_srv["min"], 2)
                    row["decode_srv_max_tps"] = _r(dec_srv["max"], 2)
                    row["decode_cli_med_tps"] = _r(dec_cli["median"], 2)
                    row["decode_cli_min_tps"] = _r(dec_cli["min"], 2)
                    row["decode_cli_max_tps"] = _r(dec_cli["max"], 2)

                    errs = [r.error for r in rs if r.error]
                    if paging.contaminated:
                        errs.append(f"{paging.flag}: {paging.reason}")
                    row["error"] = " | ".join(errs)
            finally:
                stop(proc)
                logf.close()

            audit = audit_server_log(log_path)
            row["cuda0_model_mib"] = audit.cuda0_model_mib
            row["cpu_model_mib"] = audit.cpu_model_mib
            row["kv_buf_mib"] = audit.kv_total_mib
            row["avx2"] = audit.avx2
            row["avx_vnni"] = audit.avx_vnni
            row["log_warns"] = len(audit.actionable_warnings)
            row["log_errors"] = len(audit.errors)
            row["audit_status"] = audit.status
            row["audit_flags"] = ";".join(audit.flags)

            w.writerow(row)
            fh.flush()
            print(
                f"    -> ok={row['ok']} decode={row.get('decode_srv_med_tps')} "
                f"[{row.get('decode_srv_min_tps')}..{row.get('decode_srv_max_tps')}] "
                f"ttft={row.get('ttft_med_s')}s [{row.get('ttft_min_s')}..{row.get('ttft_max_s')}] "
                f"vram={row.get('gpu_mem_peak_mb')}MiB({row.get('gpu_pstate_active')}) "
                f"paging={row.get('paging_flag')}(pgpgin={row.get('pgpgin_kb')}KB) "
                f"audit={audit.status} {row['error']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
