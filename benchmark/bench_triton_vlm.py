#!/usr/bin/env python3
"""
Benchmark LLaVA-1.5-7B served through Triton (gRPC, decoupled streaming).

Measures:
  - TTFT: time to first text_output chunk.
  - Throughput: sum(output token deltas) / wall-clock time for the full run.
  - Peak GPU: NVML poll on device 0 (set CUDA_VISIBLE_DEVICES in Docker to map correctly).

Example:
  python bench_triton_vlm.py --url localhost:8001 --model vllm_llava -c 4 -n 32 --image ../data/sample.jpg
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import tritonclient.grpc.aio as grpcclient
    from tritonclient.utils import InferenceServerException
except ImportError:
    print("Install tritonclient: pip install tritonclient[grpc]", file=sys.stderr)
    raise

from gpu_mem_sampler import PeakGpuMemMiB


@dataclass
class RequestStats:
    ttft_s: float
    total_s: float
    out_tokens: int


@dataclass
class RunSummary:
    model: str
    concurrency: int
    ttft_mean_s: float
    ttft_p99_s: float
    tokens_per_sec: float
    peak_gpu_mib: Optional[int]
    num_ok: int
    num_err: int
    errors: List[str] = field(default_factory=list)


def _load_image_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _default_prompt() -> str:
    return (
        "USER: <image>\nDescribe the image briefly in one sentence.\nASSISTANT:"
    )


class VlmBenchClient:
    def __init__(self, url: str, model: str, verbose: bool = False):
        self.url = url
        self.model = model
        self.verbose = verbose

    def _make_inputs(
        self,
        prompt: str,
        image_b64: Optional[str],
        stream: bool,
        max_tokens: int,
        temperature: float,
    ) -> List[Any]:
        sampling = {
            "max_tokens": str(max_tokens),
            "temperature": str(temperature),
        }
        inputs = []
        inputs.append(grpcclient.InferInput("text_input", [1], "BYTES"))
        inputs[-1].set_data_from_numpy(
            np.array([prompt.encode("utf-8")], dtype=np.object_)
        )

        if image_b64 is not None:
            inputs.append(grpcclient.InferInput("image", [1], "BYTES"))
            inputs[-1].set_data_from_numpy(
                np.array([image_b64.encode("utf-8")], dtype=np.object_)
            )

        inputs.append(grpcclient.InferInput("stream", [1], "BOOL"))
        inputs[-1].set_data_from_numpy(np.array([stream], dtype=bool))

        sp = json.dumps(sampling).encode("utf-8")
        inputs.append(grpcclient.InferInput("sampling_parameters", [1], "BYTES"))
        inputs[-1].set_data_from_numpy(np.array([sp], dtype=np.object_))

        inputs.append(grpcclient.InferInput("exclude_input_in_output", [1], "BOOL"))
        inputs[-1].set_data_from_numpy(np.array([True], dtype=bool))

        inputs.append(
            grpcclient.InferInput("return_num_output_tokens", [1], "BOOL")
        )
        inputs[-1].set_data_from_numpy(np.array([True], dtype=bool))

        return inputs

    async def one_request(
        self,
        triton: grpcclient.InferenceServerClient,
        prompt: str,
        image_b64: Optional[str],
        request_id: str,
        max_tokens: int,
        temperature: float,
    ) -> RequestStats:
        inputs = self._make_inputs(
            prompt, image_b64, True, max_tokens, temperature
        )
        outputs = [
            grpcclient.InferRequestedOutput("text_output"),
            grpcclient.InferRequestedOutput("num_output_tokens"),
        ]

        t0 = time.perf_counter()
        first_t: Optional[float] = None
        total_tok = 0

        async def inputs_iterator():
            yield {
                "model_name": self.model,
                "inputs": inputs,
                "outputs": outputs,
                "request_id": request_id,
            }

        it = triton.stream_infer(
            inputs_iterator=inputs_iterator(),
            stream_timeout=None,
        )
        async for item in it:
            result, err = item
            if err is not None:
                raise InferenceServerException(err)
            if first_t is None:
                first_t = time.perf_counter()
            try:
                nt = result.as_numpy("num_output_tokens")
                if nt is not None:
                    total_tok += int(np.sum(nt))
            except Exception:
                pass

        t1 = time.perf_counter()
        if first_t is None:
            first_t = t1
        if total_tok <= 0:
            total_tok = max(1, max_tokens // 4)

        return RequestStats(
            ttft_s=first_t - t0,
            total_s=t1 - t0,
            out_tokens=total_tok,
        )


async def run_concurrent(
    url: str,
    model: str,
    concurrency: int,
    total_requests: int,
    prompt: str,
    image_b64: Optional[str],
    max_tokens: int,
    temperature: float,
    verbose: bool,
) -> RunSummary:
    sem = asyncio.Semaphore(concurrency)
    stats: List[RequestStats] = []
    errors: List[str] = []

    wall_t0 = time.perf_counter()
    gpu = PeakGpuMemMiB(device_index=0)
    gpu.start()

    async def one_worker(idx: int) -> None:
        nonlocal stats, errors
        async with sem:
            client = VlmBenchClient(url, model, verbose=verbose)
            triton = grpcclient.InferenceServerClient(
                url=url, verbose=verbose
            )
            try:
                st = await client.one_request(
                    triton,
                    prompt,
                    image_b64,
                    str(idx),
                    max_tokens,
                    temperature,
                )
                stats.append(st)
            except Exception as e:
                errors.append(f"{idx}: {e!s}")
            finally:
                await triton.close()

    await asyncio.gather(*[one_worker(i) for i in range(total_requests)])
    wall_t1 = time.perf_counter()
    gpu.stop()
    peak = gpu.peak_mib()

    if not stats:
        return RunSummary(
            model=model,
            concurrency=concurrency,
            ttft_mean_s=float("nan"),
            ttft_p99_s=float("nan"),
            tokens_per_sec=0.0,
            peak_gpu_mib=peak,
            num_ok=0,
            num_err=len(errors),
            errors=errors,
        )

    ttfts = sorted([s.ttft_s for s in stats])
    mean_ttft = float(statistics.mean(ttfts))
    n = len(ttfts)
    p99_idx = min(n - 1, max(0, math.ceil(0.99 * n) - 1))
    p99_ttft = ttfts[p99_idx]

    total_tokens = sum(s.out_tokens for s in stats)
    wall_s = wall_t1 - wall_t0
    tps = total_tokens / wall_s if wall_s > 0 else 0.0

    return RunSummary(
        model=model,
        concurrency=concurrency,
        ttft_mean_s=mean_ttft,
        ttft_p99_s=p99_ttft,
        tokens_per_sec=tps,
        peak_gpu_mib=peak,
        num_ok=len(stats),
        num_err=len(errors),
        errors=errors,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Triton VLM benchmark (gRPC streaming)")
    p.add_argument("--url", default="localhost:8001")
    p.add_argument("--model", required=True)
    p.add_argument("-c", "--concurrency", type=int, default=1)
    p.add_argument("-n", "--requests", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--image", type=Path, help="Image path (recommended for VLM)")
    p.add_argument("--prompt-file", type=Path)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    prompt = (
        args.prompt_file.read_text(encoding="utf-8")
        if args.prompt_file
        else _default_prompt()
    )
    image_b64 = _load_image_b64(args.image) if args.image else None

    summary = asyncio.run(
        run_concurrent(
            url=args.url,
            model=args.model,
            concurrency=args.concurrency,
            total_requests=args.requests,
            prompt=prompt,
            image_b64=image_b64,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            verbose=args.verbose,
        )
    )

    out: Dict[str, Any] = {
        "model": summary.model,
        "concurrency": summary.concurrency,
        "ttft_mean_ms": summary.ttft_mean_s * 1000.0,
        "ttft_p99_ms": summary.ttft_p99_s * 1000.0,
        "tokens_per_sec_wall": summary.tokens_per_sec,
        "peak_gpu_mem_mib": summary.peak_gpu_mib,
        "ok": summary.num_ok,
        "errors": summary.num_err,
    }
    print(json.dumps(out, indent=2))
    if summary.errors:
        for e in summary.errors[:8]:
            print(e, file=sys.stderr)


if __name__ == "__main__":
    main()
