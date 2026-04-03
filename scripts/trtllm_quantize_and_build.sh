#!/usr/bin/env bash
#
# Reference workflow for LLaVA-1.5-7B -> TensorRT-LLM engines with FP8 KV / INT4-AWQ weights.
# This script is a **blueprint**: paths and flags depend on your TensorRT-LLM checkout version.
#
# Official multimodal + Triton docs:
#   https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/tensorrtllm_backend/docs/multimodal.html
#
# NVIDIA TensorRT-LLM quantization (quantize.py) supports FP8 and weight-only formats; for LLaVA,
# the language tower is quantized while the vision encoder is built separately.
#
# Typical steps (single GPU, 16GB is tight — prefer INT4-AWQ + smaller max batch / seq):
#   1) Clone TensorRT-LLM + tensorrtllm_backend (with submodules).
#   2) Pull HF weights: llava-hf/llava-1.5-7b-hf
#   3) Run quantize.py with --qformat fp8 --kv_cache_dtype fp8 (or AWQ recipe per Model Optimizer export).
#   4) trtllm-build with --checkpoint_dir pointing at quantized weights.
#   5) build_multimodal_engine.py for the CLIP/ViT encoder.
#   6) fill_template.py to materialize multimodal_ifb Triton model repo.
#   7) launch_triton_server.py from tensorrtllm_backend.
#
# NVIDIA Model Optimizer (optional AWQ calibration export) — follow the version pinned with your TRT-LLM container.
#
set -euo pipefail
cat <<'EOF'
This repository does not vendor TensorRT-LLM sources. On a Linux host with NVIDIA drivers + Docker:

  git clone https://github.com/NVIDIA/TensorRT-LLM.git
  git clone https://github.com/triton-inference-server/tensorrtllm_backend.git

Then follow the "LLAVA" section in:
  tensorrt_llm/triton_backend/docs/multimodal.md (or the Triton user guide multimodal page linked in README.md)

Use the NGC container tag matching your TensorRT-LLM release, e.g.:
  nvcr.io/nvidia/tritonserver:<yy.mm>-trtllm-python-py3

After engines exist, point docker/docker-compose.trtllm.yml at your filled model repository.
EOF
