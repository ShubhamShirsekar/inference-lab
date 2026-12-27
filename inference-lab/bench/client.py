"""Shared async client + helpers for llama-server's native /completion endpoint.

Why /completion instead of /v1/chat/completions: we want raw prompts and fixed-length
generations (ignore_eos) so runs are comparable. The final stream chunk carries server-side
`timings`; we record those next to our own client-side clock.
"""
from __future__ import annotations

import asyncio
import json
import math
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import aiohttp

_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

from telemetry import NAN, GpuSnapshot, read_gpu_telemetry, summarize_stats  # noqa: E402, F401

WORDS = ("cache memory token layer expert attention batch kernel bandwidth latency queue "
         "throughput decode prefill tensor vector matrix scheduler context window sample "
         "weight quantize offload thread buffer pipeline stream request slot").split()


@dataclass
class Result:
    ok: bool = False
    prompt_tokens: int = 0
    cached_tokens: int = 0
    gen_tokens: int = 0
    ttft_s: float = NAN            # request sent -> first generated token (includes queueing + prefill)
    total_s: float = NAN
    decode_tps: float = NAN        # client-side tokens/s after the first token
    itl_p95_ms: float = NAN        # inter-token latency p95 within this request
    srv_prefill_tps: float = NAN   # server-reported
    srv_decode_tps: float = NAN
    error: str = ""


def pct(values, q):
    xs = sorted(v for v in values if v == v)
    if not xs:
        return NAN
    k = (len(xs) - 1) * q / 100
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def get_text(url, timeout=5):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read().decode("utf-8", "ignore")
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e}"


def wait_ready(base_url, timeout_s=1200, proc=None):
    """Poll /health until the model is loaded (503 while loading). False if timeout or server died."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)
    return False


def gpu_telemetry() -> GpuSnapshot:
    """Return full GPU VRAM, P-state, utilization, and thermal telemetry via telemetry.py."""
    return read_gpu_telemetry()


def gpu_mem_used_mb() -> float:
    return read_gpu_telemetry().mem_used_mib


async def calibrate(session, base_url):
    """Tokens-per-word for our filler vocabulary, measured with the server's own tokenizer."""
    sample = " ".join(WORDS * 20)
    async with session.post(f"{base_url}/tokenize", json={"content": sample}) as r:
        toks = (await r.json())["tokens"]
    return len(toks) / len(sample.split())


def make_prompt(n_tokens, tok_per_word, rng, shared_prefix=""):
    """prefix + unique marker + random words. With an empty prefix the marker sits at the very start,
    which defeats prefix caching; with a shared prefix, only the tail is unique."""
    n_words = max(1, int(n_tokens / tok_per_word))
    body = " ".join(rng.choice(WORDS) for _ in range(n_words))
    return f"{shared_prefix}[{rng.random():.12f}] {body}"


async def one_request(session, base_url, prompt, n_predict, cache_prompt=False, timeout_s=1800):
    payload = {"prompt": prompt, "n_predict": n_predict, "stream": True, "temperature": 0.0,
               "ignore_eos": True, "cache_prompt": cache_prompt}
    r = Result()
    t0 = time.perf_counter()
    first, last, gaps, n_chunks = None, t0, [], 0
    try:
        async with session.post(f"{base_url}/completion", json=payload,
                                timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
            if resp.status != 200:
                r.error = f"http {resp.status}: {(await resp.text())[:200]}"
                return r
            async for raw in resp.content:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                now = time.perf_counter()
                if chunk.get("content"):
                    n_chunks += 1
                    if first is None:
                        first = now
                    else:
                        gaps.append(now - last)
                    last = now
                if chunk.get("stop"):
                    tim = chunk.get("timings") or {}
                    r.cached_tokens = int(tim.get("cache_n", 0) or 0)
                    r.prompt_tokens = (int(tim.get("prompt_n", 0) or 0) + r.cached_tokens
                                       or int(chunk.get("tokens_evaluated", 0) or 0))
                    r.gen_tokens = int(tim.get("predicted_n", 0) or 0) or n_chunks
                    r.srv_prefill_tps = float(tim.get("prompt_per_second", NAN) or NAN)
                    r.srv_decode_tps = float(tim.get("predicted_per_second", NAN) or NAN)
    except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as e:
        r.error = f"{type(e).__name__}: {e}"
        return r
    if first is None:
        r.error = "no tokens received"
        return r
    r.ok = True
    r.gen_tokens = r.gen_tokens or n_chunks
    r.ttft_s = first - t0
    r.total_s = time.perf_counter() - t0
    if n_chunks > 1 and last > first:
        r.decode_tps = (n_chunks - 1) / (last - first)
    r.itl_p95_ms = pct(gaps, 95) * 1000
    return r
