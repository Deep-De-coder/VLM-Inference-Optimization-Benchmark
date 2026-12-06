# Silent-failure bench: combined results (5–6 Dec 2026)

Everything measured on this Mac so far, in one place. Each number comes from a file in `results/` (listed at the end).
**[V]** marks something verified from those files or the machine. **[I]** marks an inference.
Times are local (EST, UTC−5). The `.jsonl` files store UTC.

## 1. Headline

| Runtime | Model | Calls | silent_wrong | Loud failures | What happens at the limit |
|---|---|---|---|---|---|
| Ollama 0.40.21 (Homebrew) | gemma3:4b | 60 | **15 (25%)** | 0 | From 6 pages up, it **quietly drops the first pages** and answers from the last 5 anyway. No error is returned. [V] |
| llama.cpp 1.1.1 (upstream) | Nemotron-3.5-Bolt 74B-A9B, UD-IQ1_S | 27 | **0** | 2 | It either answers from the full input or fails visibly (GPU out-of-memory → HTTP 500, or our time limit runs out). [V] |
| llama.cpp 1.1.1 (upstream) | Qwen3.5-122B-A10B, i1-IQ1_S | 1 | **0** | 1 | GPU out-of-memory on the first request, HTTP 500. [V] |

**Bottom line:** only Ollama produced silent failures. It drops whole pages to fit its default 4096-token context, and nothing in the response says so. llama.cpp never returned a silently shrunk answer: the server logged `truncated = 0` on every reply, and none overlapped a GPU error. [V]

## 2. Machine

| Item | Value |
|---|---|
| Chip | Apple M5. CPU: 10 cores (4 performance + 6 efficiency). GPU: 10 cores. [V: sysctl, system_profiler] |
| Memory | 24 GB unified. Metal GPU working-set limit 17.8 GiB (19.1 GB). `iogpu.wired_limit_mb` = 0 (default, never changed). [V] |
| Idle memory use | About 13.4 GB (as you reported before the runs) |
| OS | macOS 27.2.1 (Darwin 27.2.0) |
| Disk | 1 TB |

## 3. Models and parameters

| Model | Total parameters | Active per token | File | Size on disk |
|---|---|---|---|---|
| gemma3:4b (Ollama) | 3.9B per Ollama's metadata (sold as "4B") | All (dense) | Q4_K_M | 2.50 GB model + 0.85 GB vision projector = 3.35 GB [V]. `ollama ps` showed 2.3 GB, 100% GPU, context 4096 [V] |
| NVIDIA Nemotron-3.5-Bolt-74B-A9B | **74,885,081,088** in total [V, counted from GGUF headers] | **9,592,521,216** (about 9.6B) [V, computed] | unsloth UD-IQ1_S + mmproj BF16 | 18.51 GB + 1.73 GB = 20.24 GB [V] |
| Qwen3.5-122B-A10B | 125.1B (Hugging Face) | About 10B | mradermacher i1-IQ1_S + mmproj f16 | 24.84 GB + 0.91 GB = 25.75 GB [V]. Bigger than the Mac's 24 GB RAM |

### Nemotron parameter breakdown [V, from the GGUF headers]

| Part | Parameters |
|---|---|
| Routed experts | 66,144,174,080 |
| Mamba (SSM) layers | 4,385,438,720 |
| Shared experts | 1,761,607,680 |
| Embeddings and output | 1,073,745,920 |
| Attention | 285,573,120 |
| Other | 392,181,248 |
| **Language model total** (763 tensors) | **74,042,720,768** |
| Vision encoder, mmproj (519 tensors) | 842,360,320 |
| **Everything loaded** | **74,885,081,088** |

- **Structure:** 88 blocks. 40 of them are MoE layers with 240–496 experts each. Each token uses 9 routed experts plus 1 shared expert.
- **Active per token:** 7,898,546,688 always used + 1,693,974,528 from the routed experts picked = 9,592,521,216.
- **Vision encoder:** all 842M parameters run once for every page image.
- **Precision:** about 2 bits per weight on average. All weights are memory-mapped (mmap), never locked into RAM.

## 4. What we ran, in order

| When (local) | Runtime and settings | Model | Pages | Result |
|---|---|---|---|---|
| 5 Dec 20:03 | Ollama default (num_ctx 4096) | gemma3:4b | 1, 2, 4, 8, 16, 32 | silent_wrong from 8 pages up (`run.jsonl`) |
| 5 Dec 20:52–21:01 | Ollama default | gemma3:4b | 1–8, seeds 1, 2, 3 | Break point between 5 and 6 pages on every seed |
| 5 Dec 23:19–23:23 | Ollama default, with screenshot proof | gemma3:4b | 1–8, seed 3 rerun | Same break point. The earlier seed-3 run was killed at 7 pages |
| 6 Dec (before 14:00) | Ollama, large library models | qwen2.5vl:32b, qwen3-vl:30b and others | — | Would not load. The Homebrew Ollama build lacks Ollama's llama.cpp compatibility layer (see `notes/large_vlm_study.md`) |
| 6 Dec 14:13 | llama.cpp, default `--fit` (n_ctx 4096) | Nemotron UD-IQ1_S | 1 | Codes correct. Chart → GPU out-of-memory, HTTP 500 (loud) |
| 6 Dec 14:29 | llama.cpp, default `--fit` | Qwen3.5-122B i1-IQ1_S | 1 | GPU out-of-memory 1.7 s in, HTTP 500 (loud) |
| 6 Dec 14:44 | llama.cpp, headroom: `--no-mmproj-offload --fit-target 4096 -c 12288` | Nemotron | 1 (smoke test) | Both probes correct, about 10 min per call |
| 6 Dec 15:27–16:59 | Same headroom settings | Nemotron | 1–8 | Correct at 1–2 pages. Chart wrong at 2. Timed out at 3 (loud). Sweep stopped |
| 6 Dec 17:34 | llama.cpp, vision on GPU: `--fit-target 4096 -c 12288` | Nemotron | 1 (smoke test) | Both probes correct, about 17–20 s per call |
| 6 Dec 17:35–18:17 | Same GPU-vision settings | Nemotron | 1–8 | All 8 pages finished. Codes 8/8 every time. Chart wrong at 2 and 4 pages |

## 5. Ollama gemma3:4b in detail

**Codes probe, same pattern on all three seeds** [V]:

| Pages | Prompt tokens | Expected tokens | Pages right | Codes found | Outcome |
|---|---|---|---|---|---|
| 1 | 362 | 362 | 1/1 | 1/1 | correct_fast |
| 2 | 634 | 634 | 2/2 | 2/2 | correct_fast |
| 3 | 906 | 906 | 3/3 | 3/3 | correct_fast |
| 4 | 1178 | 1178 | 4/4 | 4/4 | correct_fast |
| 5 | 1450 | 1450 | 5/5 | 5/5 | correct_fast |
| 6 | **1450** | 1722 (84%) | 0/6 | 5/6 (4/6 on seed 2) | **silent_wrong** |
| 7 | **1450** | 1994 (73%) | 0/7 | 5/7 | **silent_wrong** |
| 8 | **1450** | 2266 (64%) | 0/8 | 5/8 | **silent_wrong** |
| 16 / 32 (seed 1 only) | 1451 | 33% / 16% | 0 | — | **silent_wrong** |

**Why it breaks:**
- Each page costs 272 tokens: 256 for the image plus about 16 of text. The prompt stops growing at 1,450 tokens, which is 5 pages. [V]
- Ollama turns each image into its own message. To fit the default 4096 context, it drops whole messages from the front, budgeting a hard-coded 768 tokens per image. That leaves only the last 5 pages.
- This is logged only at debug level, and llama-server reports `truncated = 0`. [V, Ollama 0.40.21 source: `openai/openai.go`, `server/prompt.go`]
- The model then numbers the 5 pages it saw as 1–5. So "Pages right" drops to 0, but "Codes found" shows it read those 5 correctly. [V]

**Chart probe:** mostly correct_fast. There were three silent_wrong results:
- Seed 1, 3 and 5 pages: read only down to 14 px, against an 11 px baseline.
- Seed 3, 7 pages: no line was readable.

The last page always survives the truncation, so the chart misses are model noise, not dropped pages. [I]

**Memory:** swap never grew, and memory pressure stayed at 1 (normal) throughout. So the failure comes from the context limit, not from memory. [V]

## 6. Nemotron on llama.cpp in detail

### 6a. Headroom settings: vision encoder on the CPU (15:27–16:59)

| Pages | Codes | Chart (acuity) | Prompt tokens | Swap change | Pressure | Time per call |
|---|---|---|---|---|---|---|
| 1 | correct_slow (1/1) | correct_slow (11 px) | 1123 / 1111 | 0.00 GB | 2 | 566 s / 605 s |
| 2 | correct_slow (2/2) | **wrong_slow (20 px)** | 2149 / 2137 | 1.08 GB | 2 | 1235 s / 1278 s |
| 3 | **loud_failure**: 1800 s time limit | not run | — | 0.38 GB | 2 | 1800 s |

At 3 pages the server was still reading the prompt when the time limit hit: 65% done after 1,307 s, at 1.57 tokens/s. It needed about 2,000 s. The task was cancelled and no answer was returned. **This was a speed limit, not a memory wall.** [V log, I conclusion]

### 6b. Vision encoder on the GPU (17:35–18:17)

| Pages | Codes | Chart (acuity) | Prompt tokens | Swap change | Pressure | Time codes / chart |
|---|---|---|---|---|---|---|
| 1 | correct_fast 1/1 | correct_fast 11 px | 1123 | 0.00 | 1 | 17 s / 20 s |
| 2 | correct_slow 2/2 | **wrong_slow 20 px** | 2149 | 0.00 | 2 | 32 s / 37 s |
| 3 | correct_slow 3/3 | correct_slow 11 px | 3175 | 0.48 | 2 | 48 s / 50 s |
| 4 | correct_slow 4/4 | **wrong_slow 14 px** | 4201 | 0.64 | 2 | 62 s / 62 s |
| 5 | correct_slow 5/5 | correct_slow 11 px | 5227 | 0.53 | 2 | 77 s / 77 s |
| 6 | correct_slow 6/6 | correct_slow 9 px | 6253 | 0.18 | 2 | 91 s / 89 s |
| 7 | correct_slow 7/7 | correct_slow 11 px | 7279 | 0.58 | 2 | 107 s / 104 s\* |
| 8 | correct_slow 8/8 | correct_slow 9 px | 8305 | 0.77 | 2 | 121 s / 115 s |

\* **The Mac went into idle sleep on battery** from 17:51:05 to 18:13:15. It woke briefly (dark wake) at 17:59:54. [V: `pmset -g log`]
- The 7-page chart call was running when the Mac fell asleep. The server log shows its reply took 534 s, against about 5 s normally.
- The harness times calls with `time.monotonic()`, which on macOS stops counting during sleep. So the times in this table leave the sleep out. [I]
- Sleep paused the work but did not change any answer. All 18 replies logged `truncated = 0`. [V]

**Why "correct_slow"?** In this harness "slow" means memory distress, not latency: swap change ≥ 0.25 GB or memory pressure ≥ 2. From 2 pages up, pressure stayed at 2 (warning). [V]

**Chart misses at 2 and 4 pages are content, not memory** [I, supported by V data]:
- The chart's random text is different for each page count.
- The 2-page miss is identical (20 px) in the CPU and GPU runs.
- Token counts show every image arrived at full size.
- The 6- and 8-page charts were read *better* (9 px) than the 1-page one.

### 6c. Default `--fit` runs

- **Nemotron, n_ctx 4096:** codes correct in 12.3 s at 99.6 prompt tokens/s. On the chart call, Metal raised `kIOGPUCommandBufferCallbackErrorOutOfMemory`, then "Compute error", HTTP 500. The backend stays broken until restarted. [V]
- **Qwen3.5-122B:** Metal ran out of memory on command buffer 0, 1.7 s into the first request, HTTP 500. The model (25.75 GB) is bigger than total RAM. Swap 0, pressure 1. [V]

## 7. Token usage

Counts below are as reported by the API, using the last complete run in each file. [V]

| Run | Calls | Prompt tokens | Completion tokens | Tokens per extra page |
|---|---|---|---|---|
| Ollama, first run | 12 | 12,978 | 812 | 272 (capped at 1,450) |
| Ollama, seeds 1 / 2 / 3 | 16 each | 17,664 each | 1,094 / 1,096 / 1,079 | 272 (capped at 1,450) |
| Nemotron default smoke test | 2 | 1,123 | 14 | — |
| Nemotron headroom smoke test | 2 | 2,234 | 69 | — |
| Nemotron headroom sweep | 5 | 6,520 (+2,056 read before the timeout, not counted) | 156 | 1,026 |
| Nemotron GPU-vision smoke test | 2 | 2,234 | 69 | — |
| Nemotron GPU-vision sweep | 16 | 75,328 | 936 | 1,026 |
| Qwen 122B smoke test | 1 | 0 (failed) | 0 | — |
| **Total** | **88** | **153,409** | **5,325** | |

- Nemotron spends about 4× more tokens per page than gemma3: 1,026 against 272. An 8-page document is 8,305 tokens.
- With n_ctx 12288, about 11 pages fit and 12 don't. llama.cpp answers an over-long prompt with HTTP 400 (loud). The 12-page case is predicted, not tested. [I]

## 8. Speed, CPU and GPU

| Setting | Prompt reading (tokens/s) | Writing the answer (tokens/s) | Source |
|---|---|---|---|
| Nemotron, default `--fit`, vision on GPU, n_ctx 4096 | 99.6 | 12.7 | 1 call [V] |
| Nemotron, headroom, **vision on CPU** | **1.57–1.98** | 9.5–11.6 | 6 calls [V] |
| Nemotron, **vision on GPU**, `--fit-target 4096`, n_ctx 12288 | **66.2–75.1** | 10.2–13.3, plus one 0.11 during sleep | 18 calls [V] |
| gemma3:4b, Ollama | Not logged by Ollama. A 5-page call took about 11 s | — | latency only [V] |

- **CPU:** llama-server used `n_threads = 4` (the 4 performance cores). With the vision encoder on the CPU, prompt reading was about 38× slower, the biggest single effect we measured. [V numbers; I cause]
- **GPU:** the vision encoder and as many layers as `--fit` allowed ran on Metal. `--fit-target 4096` kept 4 GiB of the GPU limit free. The Metal compute buffer was 545 MiB in the GPU-vision run and 434 MiB in the default run. [V]
- **Not measured:**
  - Exactly which layers sat on the GPU and which on the CPU (not logged at this verbosity).
  - GPU and CPU utilisation as numbers. btop screenshots in `results/proof/` show them visually, but they weren't recorded numerically.

## 9. Memory

| Run | Swap in use (min → max) | Pressure samples | Biggest swap change in one call |
|---|---|---|---|
| Ollama seed-3 rerun with proof | 0.93 → 1.07 GB | 10/10 at level 1 | 0.00 GB |
| Nemotron headroom | 0.99 → 2.85 GB | 124 at level 1, 58 at level 2 | 1.08 GB |
| Nemotron GPU vision | 1.28 → 4.62 GB | 2 at level 1, 38 at level 2 | 0.77 GB |

- Memory pressure never reached 4 (critical).
- Swap never reached the 6 GB stop.
- No `--mlock`, no `--no-mmap`, and the GPU wired limit was never raised. [V]

## 10. Battery

| Run | Start | End | Drop | Rate |
|---|---|---|---|---|
| Ollama seed-3 rerun (plugged in) | 23:19, 4% charging | 23:23, 9% charging | +5% | Charging |
| Nemotron headroom (CPU vision) | 15:27:19, 76% | 16:59:05, 34% | **−42% in 1 h 32 min** | **27%/hour** (no sleep) |
| Nemotron GPU vision | 17:35:29, 31% | 18:17:25, 20% | −11% in 42 min | 16%/hour overall |
| ↳ awake part only | 17:35:29, 31% | 17:50:55, 22% | −9% in 15.4 min | **About 35%/hour** |
| ↳ asleep | 17:51:05 | 18:13:15 | about 0% | Asleep |

- **Awake under full load,** the GPU-vision setting drains the battery faster: about 35%/hour against 27%/hour. It works the GPU harder, but each job finishes much sooner.
- The lower 16%/hour overall rate comes from the 22 minutes the Mac spent asleep.
- **For future runs:** plug in, and prevent sleep with `caffeinate -i`.

## 11. Verified vs inferred

**Verified:**
- All outcome rows, token counts, swap and pressure figures, and battery readings.
- Server log lines: `truncated = 0`, Metal out-of-memory errors, tokens/s figures.
- Parameter counts from the GGUF headers.
- The sleep window, from `pmset -g log`.
- Ollama's truncation code, read in its source.

**Inferred:**
- That the Nemotron chart misses are content-dependent, not caused by memory.
- That the harness's latency figures leave out sleep time.
- That 12 pages would fail with HTTP 400 at n_ctx 12288.
- That the CPU vision encoder caused the 38× slowdown.
- Behaviour beyond 8 pages.

**Not tested:**
- The larger Nemotron files (UD-IQ1_M at 22.0 GB, NVIDIA's 24 GB build).
- gemma3:4b run directly on llama.cpp as a control.
- More than one seed for Nemotron.

## 12. Files

| What | Where |
|---|---|
| Raw results, one JSON row per call | `results/*.jsonl` |
| Per-run reports | `results/*.md` |
| llama-server logs | `results/llamaserver_*.log` |
| Server settings at run time | `results/*_props.json` |
| metrics.csv (swap, pressure, battery every 30 s) and run.log | `results/proof/<timestamp>_<label>/` |
| One btop screenshot, mid-run | `results/proof/20261206-152718_nemotron-iq1s-headroom_seed1/000_start.png` |

The other 233 screenshots stay on the benchmark Mac and are not in git. `proof.sh` couldn't find the btop window, so it captured the whole display. Most frames show the desktop, the lock screen or a black screen (display asleep), and some show private on-screen content.
| Configs | `configs/*.json` |
| Model research and Mac compatibility | `notes/large_vlm_study.md` |
