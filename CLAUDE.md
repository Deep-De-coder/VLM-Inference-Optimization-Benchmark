# Project context

This repo has two parts:
- Root: an NVIDIA-only VLM benchmark (Triton, vLLM, TensorRT-LLM). It cannot run on this Mac. Leave it alone.
- silent-failure-bench/: the active work. Run all commands from that folder, using its .venv.

## What silent-failure-bench measures
Local VLM runtimes (Ollama, llama.cpp, mlx-vlm) can shrink their input near the memory limit, by dropping pages or downscaling images, and still return an answer with no error. The harness sends synthetic pages with known code words and a reading chart, then classifies each call as correct_fast, correct_slow, loud_failure, wrong_slow or silent_wrong. The headline number is the silent_wrong rate.

## Machine
Mac with 24 GB unified memory.

## Commands
- Tests: python tests/test_e2e.py
- Run: python -m sfb.run config.json
- Report: python -m sfb.report results/run.jsonl

## Status
- Tests pass against fake runtimes on Linux.
- Not yet verified: sfb/sysmon.py on macOS, and the request and usage formats of real runtimes.

## Rules
- Do not change scoring or classification in sfb/score.py without asking.
- Do not raise iogpu.wired_limit_mb or change runtime context settings unless asked. Default settings are what is being tested.
- Do not commit or push unless asked.
- Fix harness bugs with the smallest change and say what changed.
