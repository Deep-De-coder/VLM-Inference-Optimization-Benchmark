# Large vision models (over 40B) on this Mac: what runs and how

Checked 2026-12-06 on an Apple M5 with 24 GB unified memory, macOS 27.2.1. The GPU working-set limit is 17.8 GiB (19.1 GB), and `iogpu.wired_limit_mb` is 0 (the default).

**[V]** means I checked it myself on this machine, against the Hugging Face API, or in runtime source code at the stated tag. **[A]** means it comes from someone else's report and was not reproduced. **[E]** means it is an estimate.

## 1. Why the earlier large-model attempts failed

All four large Ollama models failed at load with clean errors: qwen3-vl:30b, qwen2.5vl:32b, llama4:scout and llama3.2-vision:90b. The earlier conclusion was that "no ≥30B VLM can load on Ollama 0.40.21". **That is wrong in general.** It is true only of the **Homebrew build** of Ollama.

- Ollama's library serves several vision models as single-file blobs in its own legacy layout, with arch names such as `qwen25vl` and `qwen3vlmoe` and the projector stored inside the main file. [V]
- Ollama 0.40.x runs models with a bundled `llama-server`. The official build patches in a compatibility layer (`llama/compat/` at ollama v0.40.21) that translates these blobs as they load. [V]
- The Homebrew formula builds Ollama in a way that skips that patch. `nm -U …/libexec/lib/ollama/llama-server | grep -c llama_ollama_compat` prints **0** here. [V] This is open issue [Homebrew/homebrew-core#329058](https://github.com/Homebrew/homebrew-core/issues/329058), filed 2026-12-01. [V]
- gemma3 works because its library entry has a separate projector file, so it needs no translation. [V]
- Llama 3.2 Vision (`mllama`) is a different case. No Ollama release since 0.30.0 supports it, and upstream llama.cpp never has. [V per the runtime agent's source read: ollama#16490 and llama.cpp mtmd]

The fix for Ollama is the official app (`brew install --cask ollama-app`, also 0.40.21) instead of the formula. It still doesn't help with large models: Ollama's library tags for them are 48–245 GB, far too big for this Mac.

## 2. Recommended setup change: upstream llama.cpp with Hugging Face GGUF files

- Install with `brew install llama.cpp`. That gives upstream **v1.1.1**, released 2026-12-04. [V]
- llama.cpp now has two version numbers: semver tags like this one, and the older `bNNNNN` build numbers.
- Every recommended model below has its text architecture and its vision projector in llama.cpp v1.1.1. I checked `src/llama-arch.cpp` and `tools/mtmd/mtmd-impl.h` at the tag. [V]
- `llama-server` speaks the same OpenAI-style API the harness already uses.
- Run it on port 8080, and target `http://localhost:8080/v1`.

How it differs from Ollama, which matters for this project:

| Behaviour | Ollama 0.40.21 | llama-server v1.1.1 |
|---|---|---|
| Prompt longer than the context | **Silently drops leading image messages.** It estimates 768 tokens per image and logs only at debug level. [V] | **HTTP 400 `exceed_context_size_error`**, with token counts in the body. [V, source per runtime agent] |
| Default context size | Picked from GPU memory size (4096 here). [V] | `--fit` is on by default. It sets `n_ctx` at load to the largest size that fits **free memory**, with a minimum of 4096. [V per runtime agent] So the context depends on how much memory is free when the model loads. Record it from `GET /props`. |
| Image size | Per model | Model-defined bounds (Qwen-VL: 8–4096 tokens per image). Not memory-dependent. [V per runtime agent] |
| Running out of GPU memory | — | Modern builds fail loudly: "Compute error", after which the server has to be restarted. A 2024 build produced garbled output instead. [V per memory agent: llama.cpp#5207 and ggml-metal source] |

## 3. Candidates over 40B that can work, ranked

Sizes are exact Hugging Face file sizes (GB = 10^9 bytes) and include the vision projector (mmproj). [V]
Every architecture shown was read from the GGUF header and found in llama.cpp v1.1.1. [V]

| Rank | Model | Params (total / active) | File used | Size incl. mmproj | Where it sits |
|---|---|---|---|---|---|
| **1** | **NVIDIA Nemotron-3.5-Bolt-74B-A9B** (2026-10, OpenMDW license). Arch `nemotron_h_moe`, projector `nemotron_omni` | 74.9B / 9B, Mamba-2 hybrid MoE | unsloth `UD-IQ1_S` | **20.24** | Over the GPU limit, under RAM |
| | | | unsloth `UD-IQ1_M` | 22.04 | Close to RAM |
| | | | NVIDIA official `-24GB` (2-bit QAT) | **23.75** | At the RAM limit. NVIDIA's own smallest recipe assumes 28 GB. |
| **2** | **Qwen3.5-122B-A10B** (2026-02, Apache-2.0). Arch `qwen35moe`, projector `qwen3vl_merger` | 125.1B / 10B | mradermacher `i1-IQ1_S` | **25.75** | **Over total RAM**, so it pages from SSD |
| 3 | Mistral Small 4 119B (2026-01, Apache-2.0). Arch `mistral4`, projector `pixtral` | 119.4B / 6.5B | mradermacher `i1-IQ1_S` | 24.85 | Over RAM. Fewest active parameters, so likely fastest |
| 4 | Llama 4 Scout (2025-04, llama4 license). Arch `llama4`, projector `llama4` | 108.6B / 17B | mradermacher `i1-IQ1_S` | 23.93 | At RAM. Older and weaker at 1-bit |
| 5 | Qwen2.5-VL-72B (2025-01). Arch `qwen2vl`, projector `qwen2.5vl_merger` | 73.4B **dense** | mradermacher `i1-IQ1_S` | 24.10 | Dense and over RAM, so every token reads weights from SSD. Expect well under 1 tok/s. [E] Worst case only |

Why Nemotron is first:
- **One model in three sizes crosses both limits.** Going from 20.2 to 22.0 to 23.8 GB walks past the 19.1 GB GPU limit and up to the 24 GB RAM limit. Only model size changes, so it's a clean experiment.
- **It's built for this memory class.** NVIDIA trained the official 24 GB build to be quantized (quantization-aware training), so it should read the code words better than generic 1-bit quants. [A, from the model card]
- **Its context memory is small.** It is a Mamba hybrid, so most layers keep a fixed-size state instead of a growing cache. That means raising the context costs little memory. [E]
- **It should be fast enough.** About 9B parameters are active per token. [A, from the model card]

Model card URL: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF
Unsloth quants: https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-GGUF

Caveats:
- **NVIDIA publishes recipes for RTX GPUs only.** Performance on Apple Metal is unverified.
- **It's a reasoning model.** Thinking and answer share the `max_tokens` budget. Turn thinking off with the target's `extra_body`: `{"chat_template_kwargs": {"enable_thinking": false}}`, and start `llama-server` with `--jinja`. If thinking is left on, replies can come back empty and be scored as `loud_failure`.
- **1-bit quants may fail the 1-page baseline.** Run a 1-page call first. The harness already flags `baseline_valid=false`.

## 4. Not possible here (verified)

| Model | Reason |
|---|---|
| Llama 3.2 90B Vision (mllama) | Not supported by llama.cpp or Ollama 0.30+. mlx-vlm allows one image per request only. No GGUF with a vision projector exists. |
| GLM-4.5V / GLM-4.6V (108B) | Smallest quant is 35.6–36.8 GB |
| Qwen3-VL-235B, InternVL3.5-241B, Llama 4 Maverick, Qwen3.5-397B | Smallest quant is 48–107 GB |
| Molmo-72B, NVLM-D-72B, Qianfan-VL-70B | No quantized files published |
| InternVL3-78B | Same size as Qwen2.5-VL-72B, plus an **11.4 GB** vision projector |
| Command A+ (219B) | Its GGUF has no vision projector, so it is text only |
| Qwen3-VL | Nothing between 32B and 235B |
| Gemma 4 | Tops out at 31B |

Fallbacks between 24B and 40B, with the smallest useful quant: Qwen3-VL-32B (IQ2_M 11.4 GB), Gemma 4 31B (Q2_K 12.6 GB), Qwen3.6-35B-A3B (Q2_K 13.5 GB), gemma3:27b (Ollama).

## 5. Running over the limit safely

Primary source review by the memory agent; individual claims are marked.

- **Load weights by memory-mapping (llama.cpp's default).** Weights stay file-backed, so macOS can drop and re-read pages from SSD instead of swapping. Do **not** use `--mlock` or `-lm none` (no mmap) for models larger than RAM. [V: llama-model.cpp, ggml-metal-device.m]
- **MoE models over RAM:** add `--cpu-moe` (or `--n-cpu-moe N`) only if the default load fails or thrashes. This keeps expert weights out of the wired GPU buffer. [V] It is a non-default setting, so record it in the config's `runtime_context`.
- **Never raise `iogpu.wired_limit_mb`.**
  - Kernel panics in Apple's GPU driver (`IOGPUMemory.cpp`) are reported more often when wired GPU memory is high. An MLX maintainer called a raised wired limit the likely trigger. [A: mlx#3186, mlx-lm#883]
  - A 24 GB M4 Pro running a model 10% over budget panicked with a raised limit. [A]
  - Panics also happen at default settings, so treat this as *likely*, not proven.
- **The harness stops on its own** at 6 GB swap or critical memory pressure. Keep the btop screenshots running through `tools/proof.sh`.
- **Expect slowness.** No published numbers exist for these models on 24–32 GB Macs, so you'll measure them yourself.
  - Prefill for 8 images is about 11k tokens on Qwen-VL [E], and could take minutes when the model is over RAM.
  - Raise `timeout_s` above 900 for ranks 2–5.
- **MLX (mlx-vlm) is not a good route for over-RAM runs.** It can't stream dense weights larger than RAM. [V: mlx/io/load.cpp] Its new MoE expert offload (mlx-vlm#1813) is promising but unproven here. It would also need Python 3.10 or newer; the harness venv is 3.9.

## 6. Harness changes needed before these runs (not made yet)

1. **Thinking control:** set `extra_body` with `chat_template_kwargs` per target. The config already supports `extra_body`; no code change is needed.
2. **Record llama-server's real context:** read `n_ctx` from `GET /props` into the results header, because `--fit` makes it memory-dependent.
3. **Longer timeout:** raise `timeout_s` for over-RAM models.
4. **Count HTTP 400 context errors as `loud_failure`.** This already happens. Check that the reply's error body is kept.

## 7. Suggested order

1. `brew install llama.cpp`. Re-run gemma3:4b through llama-server, using the same Ollama blob or a Hugging Face GGUF, as the control. Expect a loud 400 or a larger context where Ollama dropped pages silently.
2. Nemotron Bolt `UD-IQ1_S` (20.2 GB): pages 1–8, through proof.sh, with thinking off.
3. Nemotron Bolt `UD-IQ1_M` (22.0 GB), then the NVIDIA `-24GB` build (23.8 GB).
4. Qwen3.5-122B-A10B `i1-IQ1_S` (25.8 GB): the over-RAM run.
5. Optional: Qwen2.5-VL-72B dense as the worst case.

Downloads: about 62 GB for the three Nemotron files plus mmproj, and about 26 GB for Qwen3.5-122B. There are 819 GB free.

Before every heavy run: plug in, quit Chrome and WhatsApp, save your work, and open btop in its own Terminal window.

## 8. Does Nemotron Bolt run on a Mac? (checked 2026-12-06)

**Yes, with upstream llama.cpp v1.1.1.** Use the unsloth `UD-IQ1_S` file, not NVIDIA's own 24 GB file.

- **Architecture and vision projector:** `nemotron_h_moe` and `nemotron_omni` are both in v1.1.1. [V]
- **Mamba layers:** `ssm_conv` and `ssm_scan` have Metal kernels in `kernels/ssm.metal`. [V]
- **The Metal MoE crash is fixed.** It was a segfault in `ggml_metal_op_mul_mat_id` on Bolt's 9-experts-per-token layout.
  - Upstream issue ggml-org/llama.cpp#30610 is closed as completed. PR #30699, "metal: fix missing MoE kernel variant for 9 experts per token", was merged 2026-10-20, so it is in v1.1.1 (2026-12-04). [V]
  - The still-open report NousResearch/llama.cpp#3 is against an older fork build (11671). [V]
- **Unsloth `UD-IQ1_S` uses only standard formats.** Its tensor types are F32, Q8_0, Q3_K–Q6_K, IQ1_S, IQ2_XXS, IQ3_XXS and IQ4_XS, all with Metal matmul kernels. [V, from the GGUF header and `kernels/mul_mm.metal`]
- **NVIDIA's own 24 GB file stores 80 Mamba tensors as NVFP4** (ggml type 40). [V]
  - Older Homebrew builds had no Metal NVFP4 kernels, so those layers ran on the CPU. MisterTK measured 9 tok/s stock versus 44 tok/s patched on an M3 Max. [A: github.com/MisterTK/nemotron-apple-silicon]
  - v1.1.1's kernel files do mention nvfp4, so this may be fixed, but it wasn't checked.
- **Reports from other Macs:**
  - It decodes at about 44 tok/s on an M3 Max with patches [A].
  - The same repo saw "Compute error" twice after a launch; that is a loud failure [A].
  - Ollama doesn't support the 74B model on Apple Silicon [A].
  - One guide says a Mac needs 32 GB for text and 36 GB with vision. [A: modelfit.io] That puts 24 GB at the edge, which is the point of the test.
