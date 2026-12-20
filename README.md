# DGX Station recipes

Run DeepSeek, Inkling, GLM or Kimi on **one NVIDIA DGX Station GB300 with an RTX PRO 6000 (96 GB)**.
Each recipe starts an OpenAI-compatible server and includes the commands to check its speed and answers.

[Quick start](#quick-start) · [DeepSeek 1214 results](#deepseek-v41-flash-1214) · [RTX speedups](#what-the-second-gpu-adds)

## Choose a recipe

| Model and setup | Context | Single-stream decode |
|---|---:|---|
| [DeepSeek V4.1 Flash 1214](deepseek-v4.1-flash/README.md#openuncensored-1214) | 524,288 | **501 tok/s** · [197k-token coding session, high effort](deepseek-v4.1-flash/docs/CACHED-TOOLS.md) |
| [DeepSeek V4.1 Flash 1017](deepseek-v4.1-flash/README.md#official-1017) | 524,288 | **734 tok/s** · [Fixed coding prompt, thinking off](deepseek-v4.1-flash/RESULTS.md) |
| [Inkling 2 Small](inkling-2-small/README.md) | 262,144 | **304 tok/s** · [Python test generation, low effort](inkling-2-small/RESULTS.md) |
| [GLM-5.3-Flash FP8](glm-5.3-flash-fp8/README.md) | 524,288 | **217 tok/s** · [Fixed coding prompt, low effort](glm-5.3-flash-fp8/RESULTS.md) |
| [Kimi K3.1 Pro 2-bit](kimi-k3.1-pro/README.md) | 131,072 | **29.9 tok/s** · [Explanation, coding and summary](kimi-k3.1-pro/RESULTS.md) |

Context is the token limit per request. The **OpenUncensored 1214** and **official 1017** runs used
different prompts and reasoning settings. The paired tests below isolate the engine changes on 1214.

## DeepSeek V4.1 Flash 1214

After 178 file reads, the next reply started in **118 ms**, down from **230 ms**. The test replayed
synthetic file histories and asked the model to reply `READY`. Both the previous development build
and the updated engine used **OpenUncensored 1214**, high reasoning effort and a warm prefix cache.
Times are medians to the first streamed content, including reasoning.

| Cached history | Before | Updated | Saved |
|---|---:|---:|---:|
| 194k tokens, 178 file reads | 230 ms | **118 ms** | 49% |
| 194k tokens, 172 reads of code with many `<` operators | 369 ms | **109 ms** | 70% |
| 392k tokens, 360 file reads | 370 ms | **181 ms** | 51% |

The engine spends less time matching special tokens and initializing the output decoder. The model still
receives the full prompt. A cold 194k-token request took **4.67 seconds** to start.

In 24 paired coding runs with 2,048 output tokens each, median decode after the first token stayed
near **500 tok/s** (505 before, 501 after). Including the initial wait, the medians were 479 and 488 tok/s.

The update also corrected a sampling bias. In a test with a 50% target probability, the observed frequency
went from 41.87% to 49.89%. Both engines scored **195/200 on GSM8K** and **48/48 on mixed math and tool requests**.

[Run 1214](deepseek-v4.1-flash/README.md#openuncensored-1214) · [Measurements and reproduction steps](deepseek-v4.1-flash/docs/CACHED-TOOLS.md) · [Sampler checks](deepseek-v4.1-flash/docker/overlay-sampling/README.md)

## Quick start

Clone the repository on the Station. Choose one recipe and check its disk and memory requirements before downloading weights.

```bash
git clone https://github.com/tomascupr/dgx-station-recipes.git
cd dgx-station-recipes
```

Run the commands inside the selected directory. **A fresh `./ds41 install` downloads official 1017.**
For OpenUncensored 1214, [download and check the pinned weights first](deepseek-v4.1-flash/README.md#openuncensored-1214).

| Directory | Prepare | Start and check |
|---|---|---|
| [`deepseek-v4.1-flash/`](deepseek-v4.1-flash/) | [1214 setup](deepseek-v4.1-flash/README.md#openuncensored-1214) or [1017 setup](deepseek-v4.1-flash/README.md#official-1017) | `./ds41 up && ./ds41 status` |
| [`inkling-2-small/`](inkling-2-small/) | [Local checkpoint](inkling-2-small/README.md#quick-start) | `./inkling2 up && ./inkling2 status` |
| [`glm-5.3-flash-fp8/`](glm-5.3-flash-fp8/) | `./glm53 install` | `./glm53 up && ./glm53 status` |
| [`kimi-k3.1-pro/`](kimi-k3.1-pro/) | `./kimi install` | `./kimi up && ./kimi status` |

The 1214 download and the Kimi installer both use the Hugging Face CLI (`hf`). Kimi uses
[packed 2-bit weights](https://huggingface.co/tomcupr/Kimi-K3.1-Pro-DGX-Station-2bit).
The default ports are 30003 for DeepSeek, 30008 for Inkling, 30004 for GLM and 30005 for Kimi.

## What the second GPU adds

The recipes split the model's experts across the GB300 and the RTX. Both GPUs work on the same tokens
in parallel. Inkling and Kimi also keep some experts in Grace memory.

Each cell shows **GB300 alone → GB300 with RTX** in output tokens per second. The 8- and 32-stream
rows give totals across all clients. Speedups use the original rates before rounding.

| Workload | [DeepSeek 1017](deepseek-v4.1-flash/RESULTS.md) | [Inkling 2 Small](inkling-2-small/RESULTS.md) | [GLM-5.3-Flash](glm-5.3-flash-fp8/RESULTS.md) |
|---|---:|---:|---:|
| Coding, 1 stream | 171 → **734** (4.3×) | 139 → **304** (2.2×) | 75 → **217** (2.9×) |
| GSM8K, 1 stream | 130 → **501** (3.8×) | 122 → **260** (2.1×) | 82 → **242** (3.0×) |
| GSM8K, 8 streams | 326 → **1,373** (4.2×) | 225 → **714** (3.2×) | 147 → **617** (4.2×) |
| GSM8K, 32 streams | 584 → **2,524** (4.3×) | 499 → **1,516** (3.0×) | 176 → **633** (3.6×) |

- **DeepSeek 1017** compares [two separately tuned systems](glm-5.3-flash-fp8/RESULTS.md#deepseek-v41-flash-on-the-gb300-alone-for-the-root-readme-2026-11-06).
  They used different vLLM versions and draft counts. The GB300-only run scheduled at most 24 requests
  at once. The 1214 tests used both GPUs throughout.
- **Inkling** used the same image and seven drafts on both runs. Adding the RTX reduced the number of
  NVFP4 experts in Grace memory from 224 to 80 per layer.
- **GLM** used the same Station, image, model settings and prompts for both runs.

The coding tests generated 2,048 tokens with greedy sampling. DeepSeek and GLM used the fixed coding task
from Fraser Price's BRRR benchmark. Inkling used a Python module review. GSM8K runs used temperature 1
with reasoning enabled, measured over 60 seconds for DeepSeek and 30 seconds for GLM and Inkling.

## Credits and licence

The DeepSeek recipe builds on [Garner McCloud's original work](https://github.com/garnermccloud/dgx-station-recipes).
Tomas Cupr wrote the GLM, Inkling and Kimi recipes. GLM follows the DeepSeek design.

See the [MIT licence](LICENSE) and the third-party notices for [DeepSeek](deepseek-v4.1-flash/NOTICE),
[Inkling](inkling-2-small/NOTICE), [GLM](glm-5.3-flash-fp8/NOTICE) and [Kimi](kimi-k3.1-pro/NOTICE).
