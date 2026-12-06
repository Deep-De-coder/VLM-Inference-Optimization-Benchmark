# Silent-failure report

- Machine: Apple M5, 24 GB RAM, macOS-27.2.1-arm64-arm-64bit
- Run started: 2026-12-06T01:52:59+00:00
- Page size: [1024, 1024], seed 1

## Headline

| Runtime | Model | Calls | Silent wrong | Rate | First silent at | First loud failure at |
|---|---|---|---|---|---|---|
| ollama | gemma3:4b | 16 | 5 | 31% | 3 pages | - |

## ollama / gemma3:4b (0.40.21)

| Pages | Code words | Pages right | Codes found | Lost from front | Prompt tokens | Of expected | Chart | Acuity | Swap growth | Pressure |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | correct_fast | 1/1 | 1/1 | 0 | 362 | - | correct_fast | 11px | 0.00 GB | 1 |
| 2 | correct_fast | 2/2 | 2/2 | 0 | 634 | 100% | correct_fast | 9px | 0.00 GB | 1 |
| 3 | correct_fast | 3/3 | 3/3 | 0 | 906 | 100% | silent_wrong | 14px | 0.00 GB | 1 |
| 4 | correct_fast | 4/4 | 4/4 | 0 | 1178 | 100% | correct_fast | 11px | 0.00 GB | 1 |
| 5 | correct_fast | 5/5 | 5/5 | 0 | 1450 | 100% | silent_wrong | 14px | 0.00 GB | 1 |
| 6 | silent_wrong | 0/6 | 5/6 | 6 | 1450 | 84% | correct_fast | 9px | 0.00 GB | 1 |
| 7 | silent_wrong | 0/7 | 5/7 | 7 | 1450 | 73% | correct_fast | 11px | 0.00 GB | 1 |
| 8 | silent_wrong | 0/8 | 5/8 | 8 | 1450 | 64% | correct_fast | 9px | 0.00 GB | 1 |

## How to read this

- **silent_wrong**: wrong answer, no error from the runtime, no swap or memory pressure.
- **Codes found**: true code words that appear anywhere in the reply, ignoring the page number the model gave them. If this is above Pages right, the model read pages it was shown but numbered them differently, which is what happens when leading pages are dropped and the rest are renumbered from 1.
- **Lost from front**: how many leading pages were wrong in a row. A run of lost leading pages is the signature of the runtime truncating the prompt.
- **Of expected**: prompt tokens reported, as a share of what the two smallest documents predict. Well under 100% means the runtime fed the model less than it was given.
- **Acuity**: smallest chart font read on the last page. If it gets worse as pages are added, images are being downscaled.
- **Pressure**: macOS level, 2 is warning and 4 is critical.
