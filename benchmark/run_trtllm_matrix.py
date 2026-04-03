#!/usr/bin/env python3
"""
Run bench_trtllm_http.run_pool at concurrency 1, 4, 16 and append rows to benchmark_matrix.csv
using the same schema as run_benchmark_matrix.py (tag=trtllm by default).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from bench_trtllm_http import _default_prompt, run_pool

CONCURRENCIES = (1, 4, 16)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="ensemble")
    p.add_argument("--tag", default="trtllm")
    p.add_argument("-n", "--requests", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--image", type=Path)
    p.add_argument(
        "--image-url",
        default="https://storage.googleapis.com/sfr-vision-language-research/LAVIS/assets/merlion.png",
    )
    p.add_argument("--prompt-file", type=Path)
    root = Path(__file__).resolve().parent.parent
    p.add_argument(
        "--csv",
        type=Path,
        default=root / "results" / "benchmark_matrix.csv",
    )
    args = p.parse_args()

    prompt = (
        args.prompt_file.read_text(encoding="utf-8")
        if args.prompt_file
        else _default_prompt()
    )
    image_path = args.image if args.image else None
    image_url = None if image_path else args.image_url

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

    ts = datetime.now(timezone.utc).isoformat()

    for c in CONCURRENCIES:
        s = run_pool(
            args.url.rstrip("/"),
            args.model,
            c,
            args.requests,
            prompt,
            image_url,
            image_path,
            args.max_tokens,
            args.temperature,
        )
        w.writerow(
            [
                ts,
                args.tag,
                s.model,
                c,
                args.requests,
                f"{s.ttft_mean_ms:.3f}",
                f"{s.ttft_p99_ms:.3f}",
                f"{s.tokens_per_sec:.3f}",
                s.peak_gpu_mib if s.peak_gpu_mib is not None else "",
                s.ok,
                len(s.errors),
            ]
        )
        f.flush()
        print(
            json.dumps(
                {
                    "concurrency": c,
                    "ttft_mean_ms": s.ttft_mean_ms,
                    "tokens_per_sec": s.tokens_per_sec,
                    "peak_gpu_mib": s.peak_gpu_mib,
                }
            )
        )

    f.close()


if __name__ == "__main__":
    main()
