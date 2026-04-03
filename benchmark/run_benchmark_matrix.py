#!/usr/bin/env python3
"""
Run the gRPC benchmark at concurrency levels [1, 4, 16] and append CSV rows.

Example:
  python run_benchmark_matrix.py --url localhost:8001 --model vllm_llava --tag vllm --image ../data/sample.png
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from bench_triton_vlm import _default_prompt, run_concurrent

CONCURRENCIES = (1, 4, 16)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="localhost:8001")
    p.add_argument("--model", required=True)
    p.add_argument("--tag", required=True, help="Label column (e.g. pytorch, vllm, trtllm_awq)")
    p.add_argument("-n", "--requests", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--image", type=Path)
    p.add_argument("--prompt-file", type=Path)
    root = Path(__file__).resolve().parent.parent
    p.add_argument(
        "--csv",
        type=Path,
        default=root / "results" / "benchmark_matrix.csv",
    )
    args = p.parse_args()

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    new_file = not args.csv.exists()
    f = args.csv.open("a", newline="", encoding="utf-8")
    w = csv.writer(f)
    if new_file:
        w.writerow(
            [
                "timestamp_utc",
                "tag",
                "model",
                "concurrency",
                "requests",
                "ttft_mean_ms",
                "ttft_p99_ms",
                "tokens_per_sec_wall",
                "peak_gpu_mem_mib",
                "ok",
                "errors",
            ]
        )

    prompt = (
        args.prompt_file.read_text(encoding="utf-8")
        if args.prompt_file
        else _default_prompt()
    )

    image_b64 = None
    if args.image:
        import base64

        image_b64 = base64.b64encode(args.image.read_bytes()).decode("ascii")

    ts = datetime.now(timezone.utc).isoformat()

    for c in CONCURRENCIES:
        s = asyncio.run(
            run_concurrent(
                url=args.url,
                model=args.model,
                concurrency=c,
                total_requests=args.requests,
                prompt=prompt,
                image_b64=image_b64,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                verbose=False,
            )
        )
        w.writerow(
            [
                ts,
                args.tag,
                args.model,
                c,
                args.requests,
                f"{s.ttft_mean_s * 1000:.3f}",
                f"{s.ttft_p99_s * 1000:.3f}",
                f"{s.tokens_per_sec:.3f}",
                s.peak_gpu_mib if s.peak_gpu_mib is not None else "",
                s.num_ok,
                s.num_err,
            ]
        )
        f.flush()
        print(
            json.dumps(
                {
                    "concurrency": c,
                    "ttft_mean_ms": s.ttft_mean_s * 1000,
                    "tokens_per_sec": s.tokens_per_sec,
                    "peak_gpu_mib": s.peak_gpu_mib,
                }
            )
        )

    f.close()


if __name__ == "__main__":
    main()
