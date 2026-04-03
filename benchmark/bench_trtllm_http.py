#!/usr/bin/env python3
"""
HTTP benchmark for TensorRT-LLM multimodal Triton ensemble (generate_stream extension).

Expects a running server exposing:
  POST http://<host>:<port>/v2/models/<ensemble_model>/generate_stream

This matches the tensorrtllm_backend multimodal workflow (ensemble + preprocessing + tensorrt_llm).

Example:
  python bench_trtllm_http.py --url http://127.0.0.1:8000 --model ensemble -c 4 -n 32 \\
    --image ../data/sample.png --prompt "USER: <image>\\nDescribe the image.\\nASSISTANT:"
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from gpu_mem_sampler import PeakGpuMemMiB


@dataclass
class ReqStats:
    ttft_s: float
    total_s: float
    approx_tokens: int


@dataclass
class Summary:
    model: str
    concurrency: int
    ttft_mean_ms: float
    ttft_p99_ms: float
    tokens_per_sec: float
    peak_gpu_mib: Optional[int]
    ok: int
    errors: List[str] = field(default_factory=list)


def _default_prompt() -> str:
    return (
        "USER: <image>\nDescribe the image briefly in one sentence.\nASSISTANT:"
    )


def _count_tokens_approx(text: str) -> int:
    return max(1, len(text.split()))


def one_request(
    base: str,
    model: str,
    prompt: str,
    image_url: Optional[str],
    image_path: Optional[Path],
    max_tokens: int,
    temperature: float,
) -> ReqStats:
    url = f"{base.rstrip('/')}/v2/models/{model}/generate_stream"
    payload: Dict[str, Any] = {
        "text_input": prompt,
        "parameters": {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "beam_width": 1,
        },
    }
    if image_url:
        payload["image_url_input"] = image_url
    elif image_path:
        payload["image_url_input"] = f"file://{image_path.resolve()}"

    t0 = time.perf_counter()
    first = None
    acc_text = ""
    with requests.post(url, json=payload, stream=True, timeout=600) as r:
        r.raise_for_status()
        buf = ""
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            if line.startswith("data:"):
                line = line[5:].strip()
            if line == "[DONE]":
                break
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if first is None:
                first = time.perf_counter()
            to = obj.get("text_output")
            if isinstance(to, str):
                acc_text += to
    t1 = time.perf_counter()
    if first is None:
        first = t1
    return ReqStats(
        ttft_s=first - t0,
        total_s=t1 - t0,
        approx_tokens=_count_tokens_approx(acc_text),
    )


def run_pool(
    base: str,
    model: str,
    concurrency: int,
    n_req: int,
    prompt: str,
    image_url: Optional[str],
    image_path: Optional[Path],
    max_tokens: int,
    temperature: float,
) -> Summary:
    gpu = PeakGpuMemMiB(0)
    gpu.start()
    wall0 = time.perf_counter()
    stats: List[ReqStats] = []
    errors: List[str] = []

    def _job(_: int) -> ReqStats:
        return one_request(
            base, model, prompt, image_url, image_path, max_tokens, temperature
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(_job, i) for i in range(n_req)]
        for i, fut in enumerate(futs):
            try:
                stats.append(fut.result())
            except Exception as e:
                errors.append(f"{i}: {e!s}")

    wall1 = time.perf_counter()
    gpu.stop()

    if not stats:
        return Summary(
            model=model,
            concurrency=concurrency,
            ttft_mean_ms=float("nan"),
            ttft_p99_ms=float("nan"),
            tokens_per_sec=0.0,
            peak_gpu_mib=gpu.peak_mib(),
            ok=0,
            errors=errors,
        )

    ttfts = sorted([s.ttft_s for s in stats])
    mean_ttft = statistics.mean(ttfts) * 1000.0
    n = len(ttfts)
    p99_i = min(n - 1, max(0, math.ceil(0.99 * n) - 1))
    p99_ttft = ttfts[p99_i] * 1000.0

    total_tok = sum(s.approx_tokens for s in stats)
    wall = wall1 - wall0
    tps = total_tok / wall if wall > 0 else 0.0

    return Summary(
        model=model,
        concurrency=concurrency,
        ttft_mean_ms=mean_ttft,
        ttft_p99_ms=p99_ttft,
        tokens_per_sec=tps,
        peak_gpu_mib=gpu.peak_mib(),
        ok=len(stats),
        errors=errors,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="ensemble")
    ap.add_argument("-c", "--concurrency", type=int, default=1)
    ap.add_argument("-n", "--requests", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--image", type=Path, help="Local image file (file:// sent to server)")
    ap.add_argument(
        "--image-url",
        default="https://storage.googleapis.com/sfr-vision-language-research/LAVIS/assets/merlion.png",
        help="Public image URL (server must reach it)",
    )
    ap.add_argument("--prompt-file", type=Path)
    args = ap.parse_args()

    prompt = (
        args.prompt_file.read_text(encoding="utf-8")
        if args.prompt_file
        else _default_prompt()
    )
    image_path = args.image if args.image else None
    image_url = None if image_path else args.image_url

    s = run_pool(
        args.url,
        args.model,
        args.concurrency,
        args.requests,
        prompt,
        image_url,
        image_path,
        args.max_tokens,
        args.temperature,
    )
    print(
        json.dumps(
            {
                "model": s.model,
                "concurrency": s.concurrency,
                "ttft_mean_ms": s.ttft_mean_ms,
                "ttft_p99_ms": s.ttft_p99_ms,
                "tokens_per_sec_wall": s.tokens_per_sec,
                "peak_gpu_mem_mib": s.peak_gpu_mib,
                "ok": s.ok,
                "errors": len(s.errors),
            },
            indent=2,
        )
    )
    for e in s.errors[:8]:
        print(e, file=sys.stderr)


if __name__ == "__main__":
    main()
