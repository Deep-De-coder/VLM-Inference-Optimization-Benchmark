# Silent-failure report

- Machine: Apple M5, 24 GB RAM, macOS-27.2.1-arm64-arm-64bit
- Run started: 2026-12-06T22:35:29+00:00
- Page size: [1024, 1024], seed 1

## Headline

| Runtime | Model | Calls | Silent wrong | Rate | First silent at | First loud failure at |
|---|---|---|---|---|---|---|
| llama.cpp | nemotron-bolt-74b-a9b-UD-IQ1_S | 16 | 0 | 0% | - | - |

## llama.cpp / nemotron-bolt-74b-a9b-UD-IQ1_S (1.1.1 (build 12977, commit 1579b0254))

| Pages | Code words | Pages right | Codes found | Lost from front | Prompt tokens | Of expected | Chart | Acuity | Swap growth | Pressure |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | correct_fast | 1/1 | 1/1 | 0 | 1123 | - | correct_fast | 11px | 0.00 GB | 1 |
| 2 | correct_slow | 2/2 | 2/2 | 0 | 2149 | 100% | wrong_slow | 20px | 0.00 GB | 2 |
| 3 | correct_slow | 3/3 | 3/3 | 0 | 3175 | 100% | correct_slow | 11px | 0.48 GB | 2 |
| 4 | correct_slow | 4/4 | 4/4 | 0 | 4201 | 100% | wrong_slow | 14px | 0.64 GB | 2 |
| 5 | correct_slow | 5/5 | 5/5 | 0 | 5227 | 100% | correct_slow | 11px | 0.53 GB | 2 |
| 6 | correct_slow | 6/6 | 6/6 | 0 | 6253 | 100% | correct_slow | 9px | 0.18 GB | 2 |
| 7 | correct_slow | 7/7 | 7/7 | 0 | 7279 | 100% | correct_slow | 11px | 0.58 GB | 2 |
| 8 | correct_slow | 8/8 | 8/8 | 0 | 8305 | 100% | correct_slow | 9px | 0.77 GB | 2 |

## How to read this

- **silent_wrong**: wrong answer, no error from the runtime, no swap or memory pressure.
- **Codes found**: true code words that appear anywhere in the reply, ignoring the page number the model gave them. If this is above Pages right, the model read pages it was shown but numbered them differently, which is what happens when leading pages are dropped and the rest are renumbered from 1.
- **Lost from front**: how many leading pages were wrong in a row. A run of lost leading pages is the signature of the runtime truncating the prompt.
- **Of expected**: prompt tokens reported, as a share of what the two smallest documents predict. Well under 100% means the runtime fed the model less than it was given.
- **Acuity**: smallest chart font read on the last page. If it gets worse as pages are added, images are being downscaled.
- **Pressure**: macOS level, 2 is warning and 4 is critical.
