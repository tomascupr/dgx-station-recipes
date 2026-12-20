# DGX Station recipes

Run DeepSeek, Inkling, GLM or Kimi on a single **DGX Station GB300** with a **96 GB RTX PRO 6000**.
Each recipe gives you an OpenAI-compatible API and a benchmark you can run on your own Station.

[Quick start](#quick-start) · [Long sessions](#deepseek-v41-flash-1214) · [What the RTX adds](#what-the-second-gpu-adds)

## Choose a recipe

| Model | Context | One stream |
|---|---:|---|
| [DeepSeek V4.1 Flash 1214](deepseek-v4.1-flash/README.md#openuncensored-1214) | 524,288 | **742 tok/s** · [FastAPI webhook, thinking off](deepseek-v4.1-flash/docs/CACHED-TOOLS.md#short-coding-prompt) |
| [DeepSeek V4.1 Flash 1017](deepseek-v4.1-flash/README.md#official-1017) | 524,288 | **734 tok/s** · [FastAPI webhook, thinking off](deepseek-v4.1-flash/RESULTS.md) |
| [Inkling 2 Small](inkling-2-small/README.md) | 262,144 | **304 tok/s** · [Python test suite, low effort](inkling-2-small/RESULTS.md) |
| [GLM-5.3-Flash FP8](glm-5.3-flash-fp8/README.md) | 524,288 | **217 tok/s** · [FastAPI webhook, low effort](glm-5.3-flash-fp8/RESULTS.md) |
| [Kimi K3.1 Pro 2-bit](kimi-k3.1-pro/README.md) | 131,072 | **29.9 tok/s** · [Explain, code and summarize](kimi-k3.1-pro/RESULTS.md) |

## DeepSeek V4.1 Flash 1214

DeepSeek hits **742 tok/s** in a fresh chat with thinking off. Give it the same webhook to fix
after 178 file reads, turn reasoning up to high, and OpenUncensored 1214 still manages
[**501 tok/s**](deepseek-v4.1-flash/docs/CACHED-TOOLS.md#sustained-generation) with a 197k-token prompt.

The new engine roughly halves the pause after a tool call. We replayed three simulated coding
sessions on 1214 with the history in cache and timed the first token, including reasoning.

| What the agent had read | Before | Now | Less waiting |
|---|---:|---:|---:|
| 178 files (194k tokens) | 230 ms | **118 ms** | 49% |
| 172 files full of `<` comparisons (194k tokens) | 369 ms | **109 ms** | 70% |
| 360 files (392k tokens) | 370 ms | **181 ms** | 51% |

The server finds special tokens faster and sets up the decoder in less time. DeepSeek still
sees the whole conversation. With an empty cache, the 178-file run took **4.67 seconds** to start.

We also brought over [vLLM’s sampling fix](deepseek-v4.1-flash/docker/overlay-sampling/README.md).
A token with a 50% chance of being picked came up 41.9% of the time. Now it comes up 49.9%.

[Run 1214](deepseek-v4.1-flash/README.md#openuncensored-1214) · [Try the benchmarks](deepseek-v4.1-flash/docs/CACHED-TOOLS.md#repeat-the-checks) · [Math and tool results](deepseek-v4.1-flash/docs/CACHED-TOOLS.md#correctness)

## Quick start

Clone the repo on your Station.

```bash
git clone https://github.com/tomascupr/dgx-station-recipes.git
cd dgx-station-recipes
```

Run the commands from the recipe directory. For DeepSeek, **`./ds41 install` defaults to official 1017**.
If you want OpenUncensored 1214, [download the weights first](deepseek-v4.1-flash/README.md#openuncensored-1214).

| Directory and port | Prepare | Start and check |
|---|---|---|
| [`deepseek-v4.1-flash/`](deepseek-v4.1-flash/) · 30003 | [1214](deepseek-v4.1-flash/README.md#openuncensored-1214) or [1017](deepseek-v4.1-flash/README.md#official-1017) | `./ds41 up && ./ds41 status` |
| [`inkling-2-small/`](inkling-2-small/) · 30008 | [Local weights](inkling-2-small/README.md#quick-start) | `./inkling2 up && ./inkling2 status` |
| [`glm-5.3-flash-fp8/`](glm-5.3-flash-fp8/) · 30004 | `./glm53 install` | `./glm53 up && ./glm53 status` |
| [`kimi-k3.1-pro/`](kimi-k3.1-pro/) · 30005 | `./kimi install` | `./kimi up && ./kimi status` |

You'll need the Hugging Face CLI (`hf`) to download 1214 or Kimi's
[packed 2-bit weights](https://huggingface.co/tomcupr/Kimi-K3.1-Pro-DGX-Station-2bit).

## What the second GPU adds

Both GPUs work on each token in parallel. For DeepSeek, the GB300 runs the busiest experts
and the RTX runs the rest. [Kimi](kimi-k3.1-pro/README.md) puts its 110 busiest experts per layer on the RTX.

### One coding session

We asked DeepSeek and GLM to rewrite a [FastAPI webhook](deepseek-v4.1-flash/verify/data/fixed_prompt.txt)
from Fraser Price's BRRR benchmark and Inkling to write a pytest suite. Each model generated
2,048 tokens with greedy sampling.

| Model | GB300 alone | GB300 + RTX | Speedup |
|---|---:|---:|---:|
| [DeepSeek 1214](deepseek-v4.1-flash/docs/CACHED-TOOLS.md#short-coding-prompt) | – | **742 tok/s** | – |
| [DeepSeek 1017](deepseek-v4.1-flash/RESULTS.md) | 171 tok/s | **734 tok/s** | 4.3× |
| [Inkling 2 Small](inkling-2-small/RESULTS.md) | 139 tok/s | **304 tok/s** | 2.2× |
| [GLM-5.3-Flash](glm-5.3-flash-fp8/RESULTS.md) | 75 tok/s | **217 tok/s** | 2.9× |

We've only tried 1214 with both GPUs. The **4.3×** for 1017 compares
[two separately tuned setups](glm-5.3-flash-fp8/RESULTS.md#deepseek-v41-flash-on-the-gb300-alone-for-the-root-readme-2026-11-06)
with different vLLM versions and draft counts.

### Sharing the Station

We ran GSM8K with thinking on and added up the tokens per second across all streams.
Read each cell as **GB300 alone → GB300 + RTX**.

| Streams | [DeepSeek 1017](deepseek-v4.1-flash/RESULTS.md) | [Inkling 2 Small](inkling-2-small/RESULTS.md) | [GLM-5.3-Flash](glm-5.3-flash-fp8/RESULTS.md) |
|---|---:|---:|---:|
| 1 | 130 → **501** (3.8×) | 122 → **260** (2.1×) | 82 → **242** (3.0×) |
| 8 | 326 → **1,373** (4.2×) | 225 → **714** (3.2×) | 147 → **617** (4.2×) |
| 32 | 584 → **2,524** (4.3×) | 499 → **1,516** (3.0×) | 176 → **633** (3.6×) |

The GB300-only setup for DeepSeek 1017 ran at most 24 of the 32 requests at once.
For Inkling, the RTX cut the number of NVFP4 experts in Grace memory from 224 to 80 per layer.
GLM used the same Station and settings throughout.

## Credits and licence

The DeepSeek recipe builds on [Garner McCloud's original work](https://github.com/garnermccloud/dgx-station-recipes).
Tomas Cupr wrote the GLM, Inkling and Kimi recipes. GLM follows the DeepSeek design.

See the [MIT licence](LICENSE) and the third-party notices for [DeepSeek](deepseek-v4.1-flash/NOTICE),
[Inkling](inkling-2-small/NOTICE), [GLM](glm-5.3-flash-fp8/NOTICE) and [Kimi](kimi-k3.1-pro/NOTICE).
