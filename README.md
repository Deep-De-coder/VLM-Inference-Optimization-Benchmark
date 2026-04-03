# VLM Inference Optimization Benchmark (LLaVA-1.5-7B)

Reproducible harness to compare **three serving stacks** on **one 16GB-class GPU**, each wrapped in **NVIDIA Triton Inference Server** via Docker:

| Stack | Role |
|--------|------|
| **PyTorch + Python backend** | Baseline `transformers` forward / `generate` (Hugging Face LLaVA weights). |
| **vLLM + Triton vLLM backend** | PagedAttention and continuous batching inside vLLM’s `AsyncLLMEngine`. |
| **TensorRT-LLM + Triton tensorrtllm backend** | Quantized LLM engine (FP8 / INT4-AWQ) + separate multimodal encoder engines (built upstream). |

For every stack you benchmark at **1, 4, and 16** concurrent client requests and record **tokens/s (wall-clock aggregate)**, **time to first token (TTFT)** from streaming responses, and **peak GPU memory** (host-side NVML poll). Profiling uses **Nsight Systems (`nsys`)** for timelines / flame-style views and **Nsight Compute (`ncu`)** for kernel-level drill-down (attention / KV-related kernels).

**Expected trend (typical on recent datacenter GPUs with tuned TRT-LLM + AWQ):** TensorRT-LLM INT4-AWQ is often **~2–2.5×** higher throughput than eager PyTorch FP16 with **~35–40%** lower peak GPU memory; **vLLM** usually sits **between** PyTorch and TRT-LLM. Exact numbers depend on GPU architecture, driver, batching limits, and whether 7B FP16 fits comfortably alongside KV cache on 16GB—if not, reduce `max_model_len`, image resolution, or concurrency.

---

## Repository layout

| Path | Purpose |
|------|---------|
| `triton/repos/pytorch/pytorch_llava/` | Triton **Python** backend model (baseline). |
| `triton/repos/vllm/vllm_llava/` | Triton **vLLM** backend (`model.json` → `AsyncEngineArgs`). |
| `triton/tensorrtllm_model_repo/` | **You** place a filled multimodal TensorRT-LLM Triton repo here (from `tensorrtllm_backend`). |
| `benchmark/` | Clients + matrix runner. |
| `docker/` | Compose files per stack. |
| `scripts/` | Profiling helpers, `run_full_benchmark.sh`, `generate_summary_table.py`. |
| `results/` | CSV / profiling outputs (gitignored patterns). |

---

## Prerequisites

- **Linux host** (or WSL2 with GPU passthrough) with recent NVIDIA driver.
- **Docker** with **NVIDIA Container Toolkit** (`--gpus all`).
- **Hugging Face** access if your chosen checkpoint is gated (`export HF_TOKEN=...`).
- **Nsight Systems** and **Nsight Compute** installed on the host for profiling (optional for throughput runs).

NGC image tags in `docker/*.yml` use **`24.12`** as an example—pin to the version that matches your driver and TensorRT-LLM / CUDA stack ([NGC catalog](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tritonserver)).

### End-to-end orchestration (single driver)

Run **PyTorch → vLLM → (optional) TensorRT-LLM** in order, append all rows to `results/benchmark_matrix.csv`, and generate `results/summary_table.md`:

```bash
pip install -r requirements.txt
bash scripts/run_full_benchmark.sh
```

- **Health:** `wait_for_triton_http_ready` polls `GET http://${TRITON_HTTP_HOST:-127.0.0.1}:${TRITON_HTTP_PORT:-8000}/v2/health/ready` every **5** seconds for up to **3** minutes (override with `HEALTH_POLL_INTERVAL` / `HEALTH_TIMEOUT_SEC`). Triton’s HTTP health API is on port **8000**; gRPC benchmarks still use **8001**.
- **TensorRT-LLM (optional):** set `TRTLLM_MODEL_REPO` to an **existing** directory containing your filled multimodal model repo. If unset or missing, the TRT-LLM step is skipped and the script continues.

---

## 1) Baseline — PyTorch (Triton Python backend)

From the repository root:

```bash
docker compose -f docker/docker-compose.pytorch.yml up --pull always
```

First load can take several minutes while Triton installs `triton/repos/pytorch/pytorch_llava/1/requirements.txt` and downloads weights into the `hf_cache` volume.

**Benchmark (gRPC, streaming):**

```bash
pip install -r requirements.txt
python scripts/download_sample_data.py

python benchmark/bench_triton_vlm.py \
  --url localhost:8001 \
  --model pytorch_llava \
  --concurrency 1 \
  --requests 32 \
  --max-tokens 64 \
  --image data/sample.png
```

Sweep concurrency **1 / 4 / 16**:

```bash
export TRITON_GRPC_URL=localhost:8001
export TRITON_MODEL=pytorch_llava
export BENCHMARK_TAG=pytorch_fp16
bash scripts/run_benchmark_matrix.sh
```

---

## 2) vLLM (PagedAttention + continuous batching)

```bash
docker compose -f docker/docker-compose.vllm.yml up --pull always
```

Tune `triton/repos/vllm/vllm_llava/1/model.json` (`gpu_memory_utilization`, `max_model_len`, etc.) for 16GB.

**Benchmark:** same client; model name is `vllm_llava`.

```bash
python benchmark/bench_triton_vlm.py --url localhost:8001 --model vllm_llava -c 4 -n 32 --image data/sample.png
```

Matrix:

```bash
export TRITON_MODEL=vllm_llava
export BENCHMARK_TAG=vllm_paged
bash scripts/run_benchmark_matrix.sh
```

---

## 3) TensorRT-LLM + FP8 / INT4-AWQ (NVIDIA Model Optimizer + TRT-LLM)

This repository **does not** vendor TensorRT-LLM sources. Follow NVIDIA’s **multimodal Triton** guide to:

1. Clone **TensorRT-LLM** and **tensorrtllm_backend** (with submodules).
2. Download `llava-hf/llava-1.5-7b-hf`.
3. Run **`quantize.py`** (FP8 KV / weight formats) and **`trtllm-build`** for the language engine; build the **multimodal encoder** engine; run **`fill_template.py`** to produce the **ensemble** repository.
4. Copy the finished repo to `triton/tensorrtllm_model_repo/` (or set `TRTLLM_MODEL_REPO`).

Reference pointers:

- [Triton TensorRT-LLM multimodal workflow](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/tensorrtllm_backend/docs/multimodal.html) (LLaVA section, `llava-1.5-7b-hf`).
- `scripts/trtllm_quantize_and_build.sh` — short checklist.

**Serve:**

```bash
export TRTLLM_MODEL_REPO=/abs/path/to/multimodal_ifb
docker compose -f docker/docker-compose.trtllm.yml up
```

**Benchmark:** the multimodal stack exposes HTTP **`generate_stream`** on the **ensemble** model (name may differ if you rename it). Use:

```bash
pip install requests pynvml
python benchmark/bench_trtllm_http.py \
  --url http://127.0.0.1:8000 \
  --model ensemble \
  -c 4 -n 32 \
  --image data/sample.png
```

Token counts here are **word-count approximations** unless you wire in the TRT tokenizer output from the client.

---

## Results table (fill after runs)

| Configuration | Concurrency | Tokens/s (wall) | TTFT mean (ms) | TTFT p99 (ms) | Peak GPU (MiB) |
|---------------|-------------|-----------------|----------------|---------------|----------------|
| PyTorch FP16 | 1 | | | | |
| PyTorch FP16 | 4 | | | | |
| PyTorch FP16 | 16 | | | | |
| vLLM | 1 | | | | |
| vLLM | 4 | | | | |
| vLLM | 16 | | | | |
| TRT-LLM FP8/AWQ | 1 | | | | |
| TRT-LLM FP8/AWQ | 4 | | | | |
| TRT-LLM FP8/AWQ | 16 | | | | |

`run_benchmark_matrix.py` appends rows to `results/benchmark_matrix.csv` for the gRPC stacks.

---

## Profiling

### Nsight Systems (timeline / “flame” views)

Profile the **server process** while driving load from a second terminal:

```bash
# Example: wrap tritonserver launch (adjust command to your compose/binary)
NSYS_OUT=results/nsys_pytorch bash scripts/profile_nsys.sh \
  tritonserver --model-repository=/models
```

Open `results/nsys_pytorch.nsys-rep` in the Nsight Systems GUI. Inspect **CUDA HW**, **NVTX**, and **OS runtime** rows; correlate with client start/stop.

### Nsight Compute (kernel bottleneck)

1. Start Triton and note **`tritonserver` PID**: `pidof tritonserver`.
2. Run a short load (benchmark script).
3. Capture one or more kernels matching your fused attention / KV kernels:

```bash
sudo NCU_OUT=results/ncu_vllm bash scripts/profile_ncu.sh <PID> ".*(flash|mha|attention|kv).*"
```

Document **kernel name**, **achieved occupancy**, **memory throughput**, and **roofline** sections. Repeat **per configuration** (PyTorch, vLLM, TRT-LLM).

### Profiling report template (per configuration)

- **Config name**:
- **Top CUDA kernel(s)** (name regex / ID):
- **Interpretation** (attention vs. GEMM vs. memory vs. KV cache paging):
- **Compared to other stacks**:

---

## Implementation notes

- **TTFT (gRPC stacks):** measured client-side as time from sending the stream request to the **first** `text_output` chunk. PyTorch streaming uses a **one-chunk lookahead** so the final chunk carries Triton’s `RESPONSE_COMPLETE_FINAL` flag (first token latency is still dominated by prefill + first decode).
- **Throughput:** total output-token counts (vLLM / PyTorch backend when `return_num_output_tokens` is enabled) divided by **wall-clock** time for the full concurrent batch.
- **Peak GPU memory:** `pynvml` polling on **device index 0**; align Docker’s `NVIDIA_VISIBLE_DEVICES` with the GPU you intend to measure.
- **16GB constraint:** If FP16 7B + KV does not fit, lower `max_model_len`, `max_tokens`, or use quantization (TRT-LLM path) before chasing peak concurrency.

---

## License

Scripts and configs in this repository are provided for benchmarking and research. Respect the **LLaVA** and **Hugging Face** model licenses for checkpoints you download.
