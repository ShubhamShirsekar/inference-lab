#!/usr/bin/env python3
"""Load tester for llama-server with /proc/vmstat zero-paging gate & GPU telemetry.

Closed loop  (--mode closed --levels 1,2,4,8): N concurrent users, each sends the next request as soon
             as the previous one finishes. Measures capacity.
Open loop    (--mode open --levels 0.1,0.2,0.4 --duration 120): Poisson arrivals at the given req/s,
             regardless of how the server is doing. Reveals the saturation knee and queueing.

Examples:
  python loadtest/loadtest.py --label tuned --levels 1,2,4,8 --requests 24 --prompt-tokens 128,512,2048 --gen-tokens 128
  python loadtest/loadtest.py --label tuned-prefix --levels 1,4 --shared-prefix-tokens 1024 --cache-prompt
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import aiohttp  # noqa: E402
from client import NAN, calibrate, get_text, gpu_mem_used_mb, make_prompt, one_request, pct  # noqa: E402
from telemetry import (  # noqa: E402
    GpuSampler,
    GpuSummary,
    PagingGateResult,
    audit_server_log,
    evaluate_paging_gate,
    read_gpu_telemetry,
    read_vmstat,
    summarize_stats,
)


def mean(xs):
    xs = [x for x in xs if x == x]
    return statistics.fmean(xs) if xs else NAN


def summarize(
    level: float,
    results: list,
    wall_s: float,
    paging: PagingGateResult,
    gpu: GpuSummary,
) -> dict:
    ok = [r for r in results if r.ok]
    gen = sum(r.gen_tokens for r in ok)

    ttft_stats = summarize_stats([r.ttft_s for r in ok])
    dec_cli_stats = summarize_stats([r.decode_tps for r in ok])
    dec_srv_stats = summarize_stats([r.srv_decode_tps for r in ok])
    prefill_stats = summarize_stats([r.srv_prefill_tps for r in ok])

    return {
        "level": level,
        "requests": len(results),
        "ok": len(ok),
        "errors": len(results) - len(ok),
        "first_error": next((r.error for r in results if r.error), ""),
        "wall_s": wall_s,
        "throughput_tps": gen / wall_s if wall_s else NAN,
        "req_per_s": len(ok) / wall_s if wall_s else NAN,
        "ttft_p50_s": pct([r.ttft_s for r in ok], 50),
        "ttft_p95_s": pct([r.ttft_s for r in ok], 95),
        "ttft_p99_s": pct([r.ttft_s for r in ok], 99),
        "ttft_med_s": ttft_stats["median"],
        "ttft_min_s": ttft_stats["min"],
        "ttft_max_s": ttft_stats["max"],
        "e2e_p50_s": pct([r.total_s for r in ok], 50),
        "e2e_p95_s": pct([r.total_s for r in ok], 95),
        "e2e_p99_s": pct([r.total_s for r in ok], 99),
        "stream_decode_tps_mean": mean([r.decode_tps for r in ok]),
        "stream_decode_tps_med": dec_cli_stats["median"],
        "stream_decode_tps_min": dec_cli_stats["min"],
        "stream_decode_tps_max": dec_cli_stats["max"],
        "srv_decode_tps_med": dec_srv_stats["median"],
        "srv_decode_tps_min": dec_srv_stats["min"],
        "srv_decode_tps_max": dec_srv_stats["max"],
        "itl_p95_ms_mean": mean([r.itl_p95_ms for r in ok]),
        "prefill_tps_srv_mean": mean([r.srv_prefill_tps for r in ok]),
        "prefill_tps_srv_med": prefill_stats["median"],
        "prefill_tps_srv_min": prefill_stats["min"],
        "prefill_tps_srv_max": prefill_stats["max"],
        "prompt_tokens_mean": mean([r.prompt_tokens for r in ok]),
        "cached_tokens_mean": mean([r.cached_tokens for r in ok]),
        "paging_flag": paging.flag,
        "paging": paging.to_dict(),
        "gpu": gpu.to_dict(),
    }


async def run_closed(session, args, conc, build):
    remaining = args.requests
    results = []

    async def worker():
        nonlocal remaining
        while remaining > 0:
            remaining -= 1
            results.append(await one_request(session, args.base_url, build(), args.gen_tokens, args.cache_prompt))

    t0 = time.perf_counter()
    await asyncio.gather(*[worker() for _ in range(int(conc))])
    return results, time.perf_counter() - t0


async def run_open(session, args, rps, build, rng):
    tasks, t0, next_t = [], time.perf_counter(), 0.0
    while next_t < args.duration:
        await asyncio.sleep(max(0.0, t0 + next_t - time.perf_counter()))
        tasks.append(asyncio.create_task(
            one_request(session, args.base_url, build(), args.gen_tokens, args.cache_prompt)))
        next_t += rng.expovariate(rps)
    results = await asyncio.gather(*tasks)
    return list(results), time.perf_counter() - t0


async def main_async(args):
    rng = random.Random(args.seed)
    lens = [int(x) for x in args.prompt_tokens.split(",")]
    vram_reserve_mib = args.vram_reserve_gb * 1024.0
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
        tpw = await calibrate(s, args.base_url)
        prefix = ""
        if args.shared_prefix_tokens:
            prefix = make_prompt(args.shared_prefix_tokens, tpw, random.Random(1234)) + " "

        def build():
            return make_prompt(rng.choice(lens), tpw, rng, prefix)

        for _ in range(args.warmup):
            await one_request(s, args.base_url, build(), 32, args.cache_prompt)
        # Prime nvidia-smi binary in OS cache before taking vmstat_before
        read_gpu_telemetry()

        levels, raw = [], []
        print(
            f"{'level':>6} {'ok/req':>7} {'tok/s':>7} {'req/s':>6} {'ttft50':>7} {'ttft95':>7} "
            f"{'strm med [min..max]':>21} {'vram/ps':>11} {'paging'}"
        )
        for lv in [float(x) for x in args.levels.split(",")]:
            vm_before = read_vmstat()
            sampler = GpuSampler(interval_s=0.5, vram_reserve_mib=vram_reserve_mib).start()
            try:
                if args.mode == "closed":
                    res, wall = await run_closed(s, args, lv, build)
                else:
                    res, wall = await run_open(s, args, lv, build, rng)
            finally:
                gpu_summary = sampler.stop()
                vm_after = read_vmstat()

            paging = evaluate_paging_gate(vm_before, vm_after, max_pgpgin_kb=args.max_pgpgin_kb)
            sm = summarize(lv, res, wall, paging, gpu_summary)
            levels.append(sm)
            raw.extend({**asdict(r), "level": lv} for r in res)

            strm_s = (
                f"{sm['stream_decode_tps_med']:5.1f} "
                f"[{sm['stream_decode_tps_min']:4.1f}..{sm['stream_decode_tps_max']:4.1f}]"
            )
            vram_s = f"{gpu_summary.mem_peak_mib:.0f}M/{gpu_summary.pstate_active or '?'}"
            pg_s = f"{paging.flag}({paging.pgpgin_kb}KB)"
            if gpu_summary.flags:
                pg_s += f" GPU:{','.join(gpu_summary.flags)}"
            err_s = f"  ERR: {sm['first_error']}" if sm["errors"] else ""
            print(
                f"{lv:6g} {sm['ok']:>3}/{sm['requests']:<3} {sm['throughput_tps']:7.1f} {sm['req_per_s']:6.2f} "
                f"{sm['ttft_p50_s']:7.2f} {sm['ttft_p95_s']:7.2f} {strm_s:>21} {vram_s:>11} {pg_s}{err_s}",
                flush=True,
            )
        return levels, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--label", required=True, help="name of this server config, used in reports")
    ap.add_argument("--mode", choices=["closed", "open"], default="closed")
    ap.add_argument("--levels", default="1,2,4", help="concurrency (closed) or req/s (open), comma list")
    ap.add_argument("--requests", type=int, default=16, help="closed loop: requests per level")
    ap.add_argument("--duration", type=float, default=120, help="open loop: seconds per level")
    ap.add_argument("--prompt-tokens", default="512", help="comma list; each request samples one")
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--shared-prefix-tokens", type=int, default=0)
    ap.add_argument("--cache-prompt", action="store_true", help="allow slot prompt-cache reuse")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--server-log", default=None, help="optional llama-server log to audit and embed")
    ap.add_argument("--vram-reserve-gb", type=float, default=0.25, help="VRAM headroom threshold in GiB")
    ap.add_argument("--max-pgpgin-kb", type=int, default=0, help="max allowed pgpgin KiB per level")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    log_audit = None
    if args.server_log:
        audit = audit_server_log(args.server_log)
        log_audit = audit.to_dict()
        print(
            f"[telemetry] server log audit: {audit.status} "
            f"(CUDA0={audit.cuda0_model_mib:.0f}MiB CPU={audit.cpu_model_mib:.0f}MiB "
            f"KV={audit.kv_total_mib:.0f}MiB AVX2={audit.avx2} AVX_VNNI={audit.avx_vnni} "
            f"flags={audit.flags or 'none'})",
            flush=True,
        )

    levels, raw = asyncio.run(main_async(args))
    any_contaminated = any(lv.get("paging", {}).get("contaminated") for lv in levels)
    overall_paging_flag = "CONTAMINATED_PAGING" if any_contaminated else "CLEAN_ZERO_PAGING"
    gpu_snap = read_gpu_telemetry()

    lab_root = Path(__file__).resolve().parent.parent
    if args.out:
        out = Path(args.out)
        if not out.is_absolute():
            out = lab_root / out
    else:
        out = lab_root / "results" / f"loadtest_{args.label}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "label": args.label,
        "mode": args.mode,
        "args": vars(args),
        "gpu_mem_used_mb": gpu_mem_used_mb(),
        "telemetry": {
            "overall_paging_flag": overall_paging_flag,
            "gpu_snapshot": gpu_snap.to_dict(),
            "server_log_audit": log_audit,
        },
        "server_props": get_text(f"{args.base_url}/props"),
        "server_metrics": get_text(f"{args.base_url}/metrics"),
        "levels": levels,
        "raw": raw,
    }, indent=1))
    print(f"saved {out}  (paging={overall_paging_flag})")


if __name__ == "__main__":
    main()
