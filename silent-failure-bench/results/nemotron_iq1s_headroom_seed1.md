# Silent-failure report

- Machine: Apple M5, 24 GB RAM, macOS-27.2.1-arm64-arm-64bit
- Run started: 2026-12-06T20:27:19+00:00
- Page size: [1024, 1024], seed 1

## Headline

| Runtime | Model | Calls | Silent wrong | Rate | First silent at | First loud failure at |
|---|---|---|---|---|---|---|
| llama.cpp | nemotron-bolt-74b-a9b-UD-IQ1_S | 5 | 0 | 0% | - | 3 pages |

## llama.cpp / nemotron-bolt-74b-a9b-UD-IQ1_S (1.1.1 (build 12977, commit 1579b0254))

| Pages | Code words | Pages right | Codes found | Lost from front | Prompt tokens | Of expected | Chart | Acuity | Swap growth | Pressure |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | correct_slow | 1/1 | 1/1 | 0 | 1123 | - | correct_slow | 11px | 0.00 GB | 2 |
| 2 | correct_slow | 2/2 | 2/2 | 0 | 2149 | 100% | wrong_slow | 20px | 1.08 GB | 2 |
| 3 | loud_failure | - | - | - | - | - | - | - | 0.38 GB | 2 |

Loud failures:
- 3 pages, codes: `timeout: timed out`

## How to read this

- **silent_wrong**: wrong answer, no error from the runtime, no swap or memory pressure.
- **Codes found**: true code words that appear anywhere in the reply, ignoring the page number the model gave them. If this is above Pages right, the model read pages it was shown but numbered them differently, which is what happens when leading pages are dropped and the rest are renumbered from 1.
- **Lost from front**: how many leading pages were wrong in a row. A run of lost leading pages is the signature of the runtime truncating the prompt.
- **Of expected**: prompt tokens reported, as a share of what the two smallest documents predict. Well under 100% means the runtime fed the model less than it was given.
- **Acuity**: smallest chart font read on the last page. If it gets worse as pages are added, images are being downscaled.
- **Pressure**: macOS level, 2 is warning and 4 is critical.
