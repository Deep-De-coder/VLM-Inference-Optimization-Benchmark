#!/usr/bin/env bash
# End-to-end orchestration: PyTorch Triton → vLLM Triton → optional TensorRT-LLM Triton,
# then generate results/summary_table.md from results/benchmark_matrix.csv.
#
# Prerequisites: Linux + Docker + NVIDIA Container Toolkit; Python deps from requirements.txt.
#
# Usage (from repository root):
#   bash scripts/run_full_benchmark.sh
#
# Optional: TRT-LLM engines built and TRTLLM_MODEL_REPO=/abs/path/to/multimodal_ifb
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Triton exposes HTTP (8000) and gRPC (8001). Health uses the HTTP /v2/health/ready endpoint.
TRITON_HTTP_HOST="${TRITON_HTTP_HOST:-127.0.0.1}"
TRITON_HTTP_PORT="${TRITON_HTTP_PORT:-8000}"
TRITON_GRPC_URL="${TRITON_GRPC_URL:-localhost:8001}"
BENCHMARK_REQUESTS="${BENCHMARK_REQUESTS:-32}"
TRITON_ENSEMBLE_MODEL="${TRITON_ENSEMBLE_MODEL:-ensemble}"

# Poll interval (seconds) and total timeout (seconds) for HTTP readiness.
HEALTH_POLL_INTERVAL="${HEALTH_POLL_INTERVAL:-5}"
HEALTH_TIMEOUT_SEC="${HEALTH_TIMEOUT_SEC:-180}"

# shellcheck disable=SC2317
wait_for_triton_http_ready() {
  local host="${1:-$TRITON_HTTP_HOST}"
  local port="${2:-$TRITON_HTTP_PORT}"
  local deadline=$(( $(date +%s) + HEALTH_TIMEOUT_SEC ))
  local url="http://${host}:${port}/v2/health/ready"

  echo "[health] Waiting for Triton HTTP readiness at ${url} (poll every ${HEALTH_POLL_INTERVAL}s, timeout ${HEALTH_TIMEOUT_SEC}s)..."
  while (( $(date +%s) < deadline )); do
    local code
    code="$(curl -sS -o /dev/null -w "%{http_code}" --connect-timeout 2 --max-time 5 "$url" 2>/dev/null || echo "000")"
    if [[ "$code" == "200" ]]; then
      echo "[health] Triton is ready (${url} -> HTTP ${code})."
      return 0
    fi
    echo "[health] Not ready yet (HTTP ${code}), sleeping ${HEALTH_POLL_INTERVAL}s..."
    sleep "$HEALTH_POLL_INTERVAL"
  done

  echo "[health] ERROR: Triton did not become ready within ${HEALTH_TIMEOUT_SEC}s at ${url} (expected HTTP 200)." >&2
  echo "[health] Last curl exit may indicate connection refused or wrong host/port." >&2
  exit 1
}

compose_up_down() {
  local file="$1"
  local action="${2:-up}"
  if [[ "$action" == "up" ]]; then
    docker compose -f "$file" up -d --remove-orphans
  else
    docker compose -f "$file" down --remove-orphans
  fi
}

run_pytorch_stack() {
  echo "=== [1/3] PyTorch Triton stack ==="
  compose_up_down "$ROOT/docker/docker-compose.pytorch.yml" up
  wait_for_triton_http_ready "$TRITON_HTTP_HOST" "$TRITON_HTTP_PORT"
  export TRITON_GRPC_URL
  export TRITON_MODEL=pytorch_llava
  export BENCHMARK_TAG=pytorch
  bash "$ROOT/scripts/run_benchmark_matrix.sh"
  compose_up_down "$ROOT/docker/docker-compose.pytorch.yml" down
  echo "=== PyTorch stack torn down ==="
}

run_vllm_stack() {
  echo "=== [2/3] vLLM Triton stack ==="
  compose_up_down "$ROOT/docker/docker-compose.vllm.yml" up
  wait_for_triton_http_ready "$TRITON_HTTP_HOST" "$TRITON_HTTP_PORT"
  export TRITON_GRPC_URL
  export TRITON_MODEL=vllm_llava
  export BENCHMARK_TAG=vllm
  bash "$ROOT/scripts/run_benchmark_matrix.sh"
  compose_up_down "$ROOT/docker/docker-compose.vllm.yml" down
  echo "=== vLLM stack torn down ==="
}

run_trtllm_stack() {
  echo "=== [3/3] TensorRT-LLM Triton stack ==="
  export TRTLLM_MODEL_REPO
  compose_up_down "$ROOT/docker/docker-compose.trtllm.yml" up
  wait_for_triton_http_ready "$TRITON_HTTP_HOST" "$TRITON_HTTP_PORT"
  python "$ROOT/scripts/download_sample_data.py"
  python "$ROOT/benchmark/run_trtllm_matrix.py" \
    --url "http://${TRITON_HTTP_HOST}:${TRITON_HTTP_PORT}" \
    --model "$TRITON_ENSEMBLE_MODEL" \
    --tag trtllm \
    -n "$BENCHMARK_REQUESTS" \
    --image "$ROOT/data/sample.png" \
    --csv "$ROOT/results/benchmark_matrix.csv"
  compose_up_down "$ROOT/docker/docker-compose.trtllm.yml" down
  echo "=== TensorRT-LLM stack torn down ==="
}

python "$ROOT/scripts/download_sample_data.py"

run_pytorch_stack
run_vllm_stack

if [[ -n "${TRTLLM_MODEL_REPO:-}" ]] && [[ -d "$TRTLLM_MODEL_REPO" ]]; then
  run_trtllm_stack
else
  echo ""
  echo "[skip] TRT-LLM step skipped: set TRTLLM_MODEL_REPO to an existing model repository path to run TensorRT-LLM benchmarks."
  echo "       Example: export TRTLLM_MODEL_REPO=/path/to/multimodal_ifb"
  echo ""
fi

echo "=== Generating results/summary_table.md ==="
python "$ROOT/scripts/generate_summary_table.py" \
  --csv "$ROOT/results/benchmark_matrix.csv" \
  --out "$ROOT/results/summary_table.md"

echo "Done. See results/benchmark_matrix.csv and results/summary_table.md"
