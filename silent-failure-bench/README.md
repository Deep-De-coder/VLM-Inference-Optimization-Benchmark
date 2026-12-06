# silent-failure-bench

Does a vision-language runtime quietly shrink its input when memory gets tight?

When a local runtime runs short of memory it can do one of three things:

1. **Fail loudly**: return an error or crash.
2. **Slow down**: swap to disk.
3. **Shrink the input silently**: drop pages or downscale images, then answer quickly with no error.

Speed and memory benchmarks see the first two. They cannot see the third, and it looks like a win,
because the run is fast and uses little memory. This tool measures it.

## How it works

It generates document pages whose answers are known exactly:

- Each page shows a unique **code word** in large type. If the runtime drops a page, the model
  cannot report its code word.
- Each page has an **eye chart**: six lines of random characters from 28 px down to 7 px. If the
  runtime downscales images, the small lines go first.

It then sends documents of 1, 2, 4, 8, 16 and 32 pages to each runtime and asks two questions per
document. Every answer lands in one of five buckets:

| Outcome | Meaning |
|---|---|
| `correct_fast` | Right answer, no memory distress |
| `correct_slow` | Right answer, but macOS swapped or raised memory pressure |
| `loud_failure` | The runtime reported a problem (error, timeout, refusal, empty reply) |
| `wrong_slow` | Wrong answer while the machine was visibly struggling |
| `silent_wrong` | Wrong answer, no error, no memory distress |

The headline number is the share of calls that are `silent_wrong`.

Two extra signals say *why* an answer was wrong:

- **Token fidelity**: prompt tokens the runtime reports, against what the two smallest documents
  predict. Well under 100% means the model was fed less than it was given.
- **Lost from front**: a run of wrong leading pages is the signature of prompt truncation.

The chart question is asked about the last page, which survives truncation from the front. That is
what lets the two questions separate truncation (pages lost, chart fine) from downscaling (pages
present, chart worse).

## Quick start

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python tests/test_e2e.py          # checks the harness against four simulated runtimes
python -m sfb.pages --pages 2     # writes sample_pages/ so you can look at the test pages
```

## Running it on a Mac

Start the runtimes you want to test. All three speak the same OpenAI-style API, so the tool needs
only a URL and a model name for each.

```sh
# Ollama (default port 11434)
ollama serve
ollama pull <a vision model>

# llama.cpp (default port 8080)
llama-server -hf <a GGUF vision model repo> --port 8080

# mlx-vlm (also defaults to 8080, so move it)
mlx_vlm.server --model <an MLX vision model> --port 8081
```

Then:

```sh
cp config.example.json config.json    # fill in model names and versions
python -m sfb.run config.json
python -m sfb.report results/run.jsonl
```

Leave each runtime at its **default settings** for the first run. The point is to find out what a
runtime does when nobody has tuned it.

Run one runtime at a time if memory is the thing you are testing: three loaded models will compete
for the same RAM and blur the result.

## Pushing toward the memory limit

Page count is one way to raise the load. Model size is the other. To find the edge on a given Mac,
repeat the run with progressively larger models (for example a 2B, a 4B, a 7 to 8B and a 12B+
vision model) by adding targets to `config.json`.

## Safety

Probing a memory limit can hang or panic a Mac. The tool is built to be cautious:

- Every result is flushed to disk before the next request, so a crash loses at most one call.
- Before each step it checks swap in use and memory pressure, and stops escalating on that target
  if swap exceeds `max_swap_gb` (default 6) or pressure is critical.
- It stops a target at the first loud failure instead of pushing on.

Still: **save your work and close other apps before a run**, and do not raise
`iogpu.wired_limit_mb` to "make room". That converts more RAM into memory macOS cannot reclaim.

## Limits of this method

- **It needs a capable model.** If a model cannot read the code words on a one-page document, the
  report flags the baseline as invalid, because the results would describe the model, not the runtime.
- **"Slow" is measured system-wide.** Swap growth and memory pressure are read for the whole
  machine, so another app swapping during a call can mislabel it. Close other apps.
- **Token fidelity relies on the runtime's own count.** A runtime that reports tokens it did not
  actually process would look clean on this signal. The code-word check does not depend on it.
- **Results are specific** to one machine, one macOS version and one runtime version. Record the
  versions in `config.json`; the report prints the machine.
- **Synthetic pages are easier than real documents.** A clean result here does not prove a runtime
  handles real scans well. A dirty result does prove it mishandles simple ones.

## Status

Version 0.1. The page generator, scoring, classification, sweep logic and report are covered by
`tests/test_e2e.py`, which runs against simulated runtimes. The macOS swap and memory-pressure
monitor and the three real runtimes have **not yet been exercised**; the first real run is the test.

## Layout

```
sfb/pages.py     generate pages with known answers
sfb/client.py    one OpenAI-style client for every runtime
sfb/sysmon.py    macOS swap and memory-pressure sampling
sfb/score.py     parse replies, score them, classify outcomes
sfb/run.py       the sweep
sfb/report.py    Markdown summary
tests/           simulated runtimes and the end-to-end test
```
