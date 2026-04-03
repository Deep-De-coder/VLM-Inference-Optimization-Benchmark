#!/usr/bin/env bash
# Capture Nsight Systems timeline + CUDA API for Triton (flame graph / time line).
# Requires: nsys on PATH (CUDA toolkit / Nsight Systems).
#
# Usage:
#   NSYS_OUT=results/nsys_pytorch ./scripts/profile_nsys.sh \
#     docker compose -f docker/docker-compose.pytorch.yml run --rm tritonserver \
#     tritonserver --model-repository=/models --log-verbose=0
#
# Or profile an already-running server PID:
#   sudo nsys profile -t cuda,nvtx,osrt -o results/nsys_vllm nsys launch --wait primary -- tritonserver ...

set -euo pipefail
OUT="${NSYS_OUT:-results/nsys_triton}"
mkdir -p "$(dirname "$OUT")"

CMD=("$@")
if [[ ${#CMD[@]} -eq 0 ]]; then
  echo "Usage: NSYS_OUT=results/nsys_run $0 <command to run under nsys>"
  echo "Example: $0 tritonserver --model-repository=/models"
  exit 1
fi

nsys profile \
  --trace=cuda,nvtx,osrt,cudnn,cublas \
  --capture-range=none \
  --output "$OUT" \
  "${CMD[@]}"

echo "Wrote: ${OUT}.nsys-rep (open in Nsight Systems GUI for flame chart / timeline)"
