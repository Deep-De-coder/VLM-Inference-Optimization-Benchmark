#!/usr/bin/env bash
# Nsight Compute: profile top kernels for attention / KV-related bottlenecks.
# Replace KERNEL_REGEX with a pattern that matches your fused attention kernel name
# from a quick NCU summary pass, or use --kernel-id after listing kernels.
#
# Prerequisites:
#   - ncu on PATH (Nsight Compute)
#   - Triton server PID (same process handles CUDA kernels for that configuration)
#
# Example (single kernel name pattern - adjust after first pass):
#   sudo NCU_OUT=results/ncu_vllm ./scripts/profile_ncu.sh 12345 ".*flash.*|.*mha.*|.*attention.*"
#
# Sections useful for attention/KV:
#   --section MemoryWorkloadAnalysis --section SpeedOfLight --section Occupancy

set -euo pipefail
PID="${1:?PID required}"
KERNEL_REGEX="${2:?kernel regex required}"
OUT="${NCU_OUT:-results/ncu_triton}"
mkdir -p "$(dirname "$OUT")"

sudo ncu \
  --target-processes all \
  --kernel-regex-base regex \
  --kernel-regex "$KERNEL_REGEX" \
  --set full \
  --export "$OUT" \
  -p "$PID" \
  --launch-skip 0 --launch-count 1

echo "Wrote Nsight Compute report under: ${OUT}.*"
