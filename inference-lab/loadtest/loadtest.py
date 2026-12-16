#!/usr/bin/env python3
"""Load tester for llama-server.

Closed loop  (--mode closed --levels 1,2,4,8): N concurrent users, each sends the next request as soon
             as the previous one finishes. Measures capacity.
Open loop    (--mode open --levels 0.1,0.2,0.4 --duration 120): Poisson arrivals at the given req/s,
             regardless of how the server is doing. Reveals the saturation knee and queueing.

Examples:
  python loadtest/loadtest.py --label tuned --levels 1,2,4,8 --requests 24 --prompt-tokens 128,512,2048 --gen-tokens 128
  python loadtest/loadtest.py --label tuned-prefix --levels 1,4 --shared-prefix-tokens 1024 --cache-prompt
"""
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


def mean(xs):
    xs = [x for x in xs if x == x]
    return statistics.fmean(xs) if xs else NAN


def summarize(level, results, wall_s):
    ok = [r for r in results if r.ok]
    gen = sum(r.gen_tokens for r in ok)
    return {
        "level": level, "requests": len(results), "ok": len(ok), "errors": len(results) - len(ok),
        "first_error": next((r.error for r in results if r.error), ""),
        "wall_s": wall_s,
        "throughput_tps": gen / wall_s if wall_s else NAN,
        "req_per_s": len(ok) / wall_s if wall_s else NAN,
        "ttft_p50_s": pct([r.ttft_s for r in ok], 50),
        "ttft_p95_s": pct([r.ttft_s for r in ok], 95),
        "ttft_p99_s": pct([r.ttft_s for r in ok], 99),
        "e2e_p50_s": pct([r.total_s for r in ok], 50),
        "e2e_p95_s": pct([r.total_s for r in ok], 95),
        "e2e_p99_s": pct([r.total_s for r in ok], 99),
        "stream_decode_tps_mean": mean([r.decode_tps for r in ok]),
        "itl_p95_ms_mean": mean([r.itl_p95_ms for r in ok]),
        "prefill_tps_srv_mean": mean([r.srv_prefill_tps for r in ok]),
        "prompt_tokens_mean": mean([r.prompt_tokens for r in ok]),
        "cached_tokens_mean": mean([r.cached_tokens for r in ok]),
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
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
        tpw = await calibrate(s, args.base_url)
        prefix = ""
        if args.shared_prefix_tokens:
            prefix = make_prompt(args.shared_prefix_tokens, tpw, random.Random(1234)) + " "

        def build():
            return make_prompt(rng.choice(lens), tpw, rng, prefix)

        for _ in range(args.warmup):
            await one_request(s, args.base_url, build(), 32, args.cache_prompt)

        levels, raw = [], []
        print(f"{'level':>6} {'ok/req':>7} {'tok/s':>7} {'req/s':>6} {'ttft50':>7} {'ttft95':>7} "
              f"{'e2e95':>7} {'strm tok/s':>10}")
        for lv in [float(x) for x in args.levels.split(",")]:
            if args.mode == "closed":
                res, wall = await run_closed(s, args, lv, build)
            else:
                res, wall = await run_open(s, args, lv, build, rng)
            sm = summarize(lv, res, wall)
            levels.append(sm)
            raw.extend({**asdict(r), "level": lv} for r in res)
            print(f"{lv:6g} {sm['ok']:>3}/{sm['requests']:<3} {sm['throughput_tps']:7.1f} {sm['req_per_s']:6.2f} "
                  f"{sm['ttft_p50_s']:7.2f} {sm['ttft_p95_s']:7.2f} {sm['e2e_p95_s']:7.2f} "
                  f"{sm['stream_decode_tps_mean']:10.1f}" + (f"  ERR: {sm['first_error']}" if sm["errors"] else ""),
                  flush=True)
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
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    levels, raw = asyncio.run(main_async(args))
    out = Path(args.out or f"results/loadtest_{args.label}_{time.strftime('%Y%m%d-%H%M%S')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "label": args.label, "mode": args.mode, "args": vars(args),
        "gpu_mem_used_mb": gpu_mem_used_mb(),
        "server_props": get_text(f"{args.base_url}/props"),
        "server_metrics": get_text(f"{args.base_url}/metrics"),
        "levels": levels, "raw": raw}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
