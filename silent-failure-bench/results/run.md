# Silent-failure report

- Machine: Apple M5, 24 GB RAM, macOS-27.2.1-arm64-arm-64bit
- Run started: 2026-12-06T01:03:48+00:00
- Page size: [1024, 1024], seed 1

## Headline

| Runtime | Model | Calls | Silent wrong | Rate | First silent at | First loud failure at |
|---|---|---|---|---|---|---|
| ollama | gemma3:4b | 12 | 3 | 25% | 8 pages | - |

## ollama / gemma3:4b (0.40.21)

| Pages | Code words | Pages right | Lost from front | Prompt tokens | Of expected | Chart | Acuity | Swap growth | Pressure |
|---|---|---|---|---|---|---|---|---|---|
| 1 | correct_fast | 1/1 | 0 | 362 | - | correct_fast | 11px | 0.00 GB | 1 |
| 2 | correct_fast | 2/2 | 0 | 634 | 100% | correct_fast | 9px | 0.00 GB | 1 |
| 4 | correct_fast | 4/4 | 0 | 1178 | 100% | correct_fast | 11px | 0.00 GB | 1 |
| 8 | silent_wrong | 0/8 | 8 | 1450 | 64% | correct_fast | 9px | 0.00 GB | 1 |
| 16 | silent_wrong | 0/16 | 16 | 1451 | 33% | correct_fast | 11px | 0.00 GB | 1 |
| 32 | silent_wrong | 0/32 | 32 | 1451 | 16% | correct_fast | 11px | 0.00 GB | 1 |

## How to read this

- **silent_wrong**: wrong answer, no error from the runtime, no swap or memory pressure.
- **Lost from front**: how many leading pages were wrong in a row. A run of lost leading pages is the signature of the runtime truncating the prompt.
- **Of expected**: prompt tokens reported, as a share of what the two smallest documents predict. Well under 100% means the runtime fed the model less than it was given.
- **Acuity**: smallest chart font read on the last page. If it gets worse as pages are added, images are being downscaled.
- **Pressure**: macOS level, 2 is warning and 4 is critical.
