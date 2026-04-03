#!/usr/bin/env python3
"""
Read results/benchmark_matrix.csv and write results/summary_table.md with a comparison table
and throughput ratios vs PyTorch at concurrency 16.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _parse_float(s: str) -> Optional[float]:
    s = (s or "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def load_latest_rows(csv_path: Path) -> Dict[Tuple[str, int], dict]:
    """Keep the last row per (tag, concurrency) by timestamp order."""
    if not csv_path.exists():
        return {}
    rows: List[dict] = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)
    rows.sort(key=lambda x: x.get("timestamp_utc", ""))
    latest: Dict[Tuple[str, int], dict] = {}
    for row in rows:
        try:
            tag = row["tag"].strip()
            c = int(row["concurrency"])
        except (KeyError, ValueError):
            continue
        latest[(tag, c)] = row
    return latest


def display_name(tag: str) -> str:
    t = tag.lower()
    if t == "pytorch":
        return "PyTorch"
    if t == "vllm":
        return "vLLM"
    if t in ("trtllm", "tensorrt-llm", "tensorrt_llm"):
        return "TensorRT-LLM"
    return tag


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--csv", type=Path, default=root / "results" / "benchmark_matrix.csv")
    ap.add_argument("--out", type=Path, default=root / "results" / "summary_table.md")
    args = ap.parse_args()

    latest = load_latest_rows(args.csv)

    tags_order = ["pytorch", "vllm", "trtllm"]
    conc_order = [1, 4, 16]

    lines: List[str] = []
    lines.append("# Benchmark summary")
    lines.append("")
    lines.append(
        "| Backend | Concurrency | TTFT mean (ms) | Tokens/s (wall) | Peak GPU (MiB) |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: |")

    for tag in tags_order:
        for c in conc_order:
            row = latest.get((tag, c))
            if row is None:
                continue
            ttft = row.get("ttft_mean_ms", "").strip()
            tps = row.get("tokens_per_sec_wall", "").strip()
            peak = row.get("peak_gpu_mem_mib", "").strip()
            lines.append(
                f"| {display_name(tag)} | {c} | {ttft} | {tps} | {peak} |"
            )

    lines.append("")
    lines.append("## Throughput ratio vs PyTorch (concurrency 16)")
    lines.append("")
    lines.append(
        "| Backend | Throughput ratio vs PyTorch @ c=16 |"
    )
    lines.append("| --- | ---: |")

    base_row = latest.get(("pytorch", 16))
    base_tps = _parse_float(base_row["tokens_per_sec_wall"]) if base_row else None

    if base_tps is None or base_tps <= 0:
        lines.append(
            "| *baseline* | PyTorch @ c=16 not found or invalid; cannot compute ratios. |"
        )
    else:
        lines.append(f"| PyTorch | 1.00× |")
        for tag in ("vllm", "trtllm"):
            row = latest.get((tag, 16))
            if row is None:
                lines.append(f"| {display_name(tag)} | — |")
                continue
            tps = _parse_float(row.get("tokens_per_sec_wall", ""))
            if tps is None:
                lines.append(f"| {display_name(tag)} | — |")
            else:
                ratio = tps / base_tps
                lines.append(f"| {display_name(tag)} | {ratio:.2f}× |")

    lines.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
