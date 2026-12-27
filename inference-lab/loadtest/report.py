#!/usr/bin/env python3
"""Turn loadtest JSON files into charts + a markdown report.
usage: python loadtest/report.py results/loadtest_*.json --out report/"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METRICS = [("throughput_tps", "Aggregate throughput (tok/s)"),
           ("stream_decode_tps_mean", "Per-stream decode speed (tok/s)"),
           ("ttft_p95_s", "Time to first token, p95 (s)"),
           ("e2e_p95_s", "End-to-end latency, p95 (s)")]
COLS = [("level", "level", "{:g}"), ("ok", "ok", "{}"), ("errors", "err", "{}"),
        ("throughput_tps", "agg tok/s", "{:.1f}"), ("req_per_s", "req/s", "{:.2f}"),
        ("stream_decode_tps_mean", "stream tok/s", "{:.1f}"), ("ttft_p50_s", "ttft p50", "{:.2f}"),
        ("ttft_p95_s", "ttft p95", "{:.2f}"), ("ttft_p99_s", "ttft p99", "{:.2f}"),
        ("e2e_p95_s", "e2e p95", "{:.2f}"), ("itl_p95_ms_mean", "itl p95 ms", "{:.0f}")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="report")
    a = ap.parse_args()
    runs = [json.loads(Path(f).read_text()) for f in a.files]
    lab_root = Path(__file__).resolve().parent.parent
    out = Path(a.out)
    if not out.is_absolute():
        out = lab_root / out
    out.mkdir(parents=True, exist_ok=True)
    xlabel = "concurrent users" if runs[0]["mode"] == "closed" else "arrival rate (req/s)"

    for key, title in METRICS:
        plt.figure(figsize=(6.5, 4))
        for run in runs:
            plt.plot([l["level"] for l in run["levels"]], [l[key] for l in run["levels"]],
                     marker="o", label=run["label"])
        plt.xlabel(xlabel); plt.ylabel(title); plt.grid(alpha=.3); plt.legend(); plt.tight_layout()
        plt.savefig(out / f"{key}.png", dpi=150)
        plt.close()

    md = ["# Load test report", ""]
    for run, f in zip(runs, a.files):
        ar = run["args"]
        md += [f"## {run['label']}  ({run['mode']} loop)", "",
               f"source: `{Path(f).name}` | prompt tokens: {ar['prompt_tokens']} | gen tokens: {ar['gen_tokens']} | "
               f"shared prefix: {ar['shared_prefix_tokens']} | cache_prompt: {ar['cache_prompt']} | "
               f"VRAM used: {run['gpu_mem_used_mb']:.0f} MB", "",
               "| " + " | ".join(c[1] for c in COLS) + " |", "|" + "---|" * len(COLS)]
        for l in run["levels"]:
            md.append("| " + " | ".join(fmt.format(l[k]) for k, _, fmt in COLS) + " |")
        md.append("")
    md += ["## Charts", ""] + [f"![{t}]({k}.png)" for k, t in METRICS]
    (out / "report.md").write_text("\n".join(md))
    print(f"wrote {out}/report.md and {len(METRICS)} charts")


if __name__ == "__main__":
    main()
