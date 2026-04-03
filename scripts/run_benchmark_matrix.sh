#!/usr/bin/env bash
# Run gRPC matrix benchmark against a live Triton gRPC endpoint (PyTorch or vLLM repos).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/benchmark"
URL="${TRITON_GRPC_URL:-localhost:8001}"
MODEL="${TRITON_MODEL:-vllm_llava}"
TAG="${BENCHMARK_TAG:-run}"
REQS="${BENCHMARK_REQUESTS:-32}"
IMAGE="${ROOT}/data/sample.png"
python "$ROOT/scripts/download_sample_data.py"
python run_benchmark_matrix.py --url "$URL" --model "$MODEL" --tag "$TAG" --image "$IMAGE" -n "$REQS" \
  --csv "$ROOT/results/benchmark_matrix.csv"
