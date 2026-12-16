#!/usr/bin/env python3
"""Grid-sweep llama-server flags; for each combo start the server, probe single-stream speed, log a CSV row.

usage: python bench/sweep.py bench/grids/offload.json --out results/offload.csv
Needs env vars used inside the grid file (e.g. MODEL, LAB): `source scripts/env.sh` first.
A grid value of "__omit__" drops the flag for that combo; null means flag-only (no value).
"""
import argparse
import asyncio
import csv
import itertools
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aiohttp  # noqa: E402
from client import NAN, calibrate, gpu_mem_used_mb, make_prompt, one_request, wait_ready  # noqa: E402

FIELDS = ["idx", "config", "ok", "load_s", "gpu_mem_mb", "ttft_s", "prefill_tps",
          "decode_tps_srv", "decode_tps_client", "error"]


def expand(grid):
    keys = list(grid)
    for vals in itertools.product(*(grid[k] for k in keys)):
        combo, args = dict(zip(keys, vals)), []
        for k, v in combo.items():
            if v == "__omit__":
                continue
            args.append(k)
            if v is not None:
                args.append(str(v))
        yield combo, args


async def probe(base_url, p):
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
        tpw = await calibrate(s, base_url)
        rng = random.Random(0)
        await one_request(s, base_url, make_prompt(32, tpw, rng), 32)  # warm-up: pages weights in, builds graphs
        return [await one_request(s, base_url, make_prompt(p["prompt_tokens"], tpw, rng), p["gen_tokens"])
                for _ in range(p["repeats"])]


def mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else NAN


def stop(proc):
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
    a = ap.parse_args()

    g = json.loads(os.path.expandvars(Path(a.grid_file).read_text()))
    base_url = f"http://127.0.0.1:{a.port}"
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    logdir = out.parent / "server_logs"
    logdir.mkdir(exist_ok=True)
    new = not out.exists()
    with out.open("a", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        if new:
            w.writeheader()
        for idx, (combo, extra) in enumerate(expand(g["grid"])):
            cmd = [g["server_bin"], *g["base_args"], *extra, "--host", "127.0.0.1", "--port", str(a.port)]
            print(f"[{idx}] {json.dumps(combo)}", flush=True)
            row = {"idx": idx, "config": json.dumps(combo), "ok": False, "error": ""}
            logf = open(logdir / f"{out.stem}_{idx}.log", "w")
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
            t0 = time.time()
            try:
                if not wait_ready(base_url, a.load_timeout, proc):
                    row["error"] = "server failed to start (OOM? bad flag?) see log"
                else:
                    row["load_s"] = round(time.time() - t0, 1)
                    rs = asyncio.run(probe(base_url, g["probe"]))
                    ok = [r for r in rs if r.ok]
                    row["ok"] = bool(ok)
                    row["gpu_mem_mb"] = gpu_mem_used_mb()
                    row["ttft_s"] = round(mean([r.ttft_s for r in ok]), 3)
                    row["prefill_tps"] = round(mean([r.srv_prefill_tps for r in ok]), 2)
                    row["decode_tps_srv"] = round(mean([r.srv_decode_tps for r in ok]), 2)
                    row["decode_tps_client"] = round(mean([r.decode_tps for r in ok]), 2)
                    row["error"] = next((r.error for r in rs if r.error), "")
            finally:
                stop(proc)
                logf.close()
            w.writerow(row)
            fh.flush()
            print(f"    -> ok={row['ok']} decode={row.get('decode_tps_srv')} prefill={row.get('prefill_tps')} "
                  f"vram={row.get('gpu_mem_mb')} {row['error']}", flush=True)


if __name__ == "__main__":
    main()
