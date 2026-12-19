# DGX Station recipes

Serving recipes for an NVIDIA **DGX Station GB300**, each one a tested, one-command way to run a model on it and
get a private, OpenAI-compatible endpoint:

- **[`inkling-2-small/`](inkling-2-small/), Inkling 2 Small (native NVFP4 + MXFP8 + DSpark): by Tomas Cupr.**
  A 366.5 GiB hybrid MoE checkpoint served at **304 tok/s** (coding, 1 stream) and **1,516 tok/s** (32 streams)
  via a zero-patch vLLM hook, an RTX PRO 6000 SM120 Triton sidecar, pinned Grace NVLink-C2C `HummingNVFP4Experts`
  spill, 3-way CUDA stream overlap, FULL CUDA graphs, and DSpark MTP (`97.5%` GSM8K-200, `3/3` 220K needle).
- **[`kimi-k3.1-pro/`](kimi-k3.1-pro/), Kimi K3.1 Pro (2-bit experts): by Tomas Cupr.** A 2.78-trillion-parameter
  model with a 1.45 TiB checkpoint, whole, at about 30 tokens/s on the Station plus an RTX PRO 6000: routed experts
  repacked to 2 bits and spread over the RTX, the GB300 and Grace memory, under stock vLLM. Weights:
  [tomcupr/Kimi-K3.1-Pro-DGX-Station-2bit](https://huggingface.co/tomcupr/Kimi-K3.1-Pro-DGX-Station-2bit).
- **[`glm-5.3-flash-fp8/`](glm-5.3-flash-fp8/), GLM-5.3-Flash (native FP8): by Tomas Cupr, new in this
  repository.** It takes the design of the DeepSeek recipe below to a different model, with its own expert
  routing, sidecar and kernels.
- **[DeepSeek V4.1 Flash](deepseek-v4.1-flash/)** builds on
  [Garner McCloud's recipe](https://github.com/garnermccloud/dgx-station-recipes).
  This fork fixes speculative sampling and reduces the wait on long cached coding sessions.
  The installer still downloads the official 1017 checkpoint. The
  [December tests](deepseek-v4.1-flash/docs/CACHED-TOOLS.md) used the same 1214 weights on both sides.

Every recipe carries its own CLI, docs, measured results and licence notices, so you can copy a recipe's directory
on its own. The GLM, Inkling, and DeepSeek recipes add one GPU, an **RTX PRO 6000 (96 GB)**: none of these checkpoints fit in
the GB300's HBM, so cold MoE experts live on the RTX and run in a sidecar process overlapped with the GB300.
Without it, the GB300 reads those experts from Grace memory on every step; with it, all three run **2-4x faster** on the same box.

Output tokens per second, with and without the RTX, the same shapes across all three models (footnotes):

| model | setup | code, 1 stream ¹ | reasoning, 1 stream ² | 8 streams ² | 32 streams ² |
|---|---|---|---|---|---|
| GLM-5.3-Flash (native FP8) | GB300 alone ³ | 75 | 82 | 147 | 176 |
| | GB300 + RTX PRO 6000: [`glm-5.3-flash-fp8/`](glm-5.3-flash-fp8/), by Tomas Cupr | **217** | **242** | **617** | **633** |
| | **speedup** | **2.9x** | **3.0x** | **4.2x** | **3.6x** |
| Inkling 2 Small (NVFP4 + MXFP8) | GB300 alone ⁵ | 139 | 122 | 225 | 499 |
| | GB300 + RTX PRO 6000: [`inkling-2-small/`](inkling-2-small/), by Tomas Cupr | **304** | **260** | **714** | **1,516** |
| | **speedup** | **2.2x** | **2.1x** | **3.2x** | **3.0x** |
| DeepSeek-V4.1-Flash-1017 | GB300 alone ⁴ | 171 | 130 | 326 | 584 |
| | GB300 + RTX PRO 6000: [`deepseek-v4.1-flash/`](deepseek-v4.1-flash/), by Garner McCloud | **734** | **501** | **1,373** | **2,524** |
| | **speedup** | **4.3x** | **3.8x** | **4.2x** | **4.3x** |

1. The same fixed coding prompt (the coding task of Fraser Price's BRRR bench), greedy, 2,048 tokens out.
   DeepSeek runs it with thinking off; GLM-5.3-Flash and Inkling 2 Small run it at reasoning effort low.
2. GSM8K questions at temperature 1.0 with thinking on (GLM: effort max; Inkling: effort high), each stream asking
   the next question when one ends; aggregate over all streams.
3. Stock vLLM on the GB300 with the RTX unused: the experts that do not fit in HBM stay in Grace memory and are read
   over NVLink-C2C on every step (`glm-5.3-flash-fp8/baseline/serve-glm53-gb300-stock.sh`). Same box, image, model
   flags and benchmark as the recipe row below it.
4. vLLM's own DGX Station configuration for this model (recipes.vllm.ai, image v0.32.0) on the GB300 with the RTX
   unused, experts in Grace memory as in 3. It is tuned for the GB300 alone (3 speculative drafts instead of 5) and
   runs at most 24 requests at once (`glm-5.3-flash-fp8/baseline/serve-deepseek-gb300-stock.sh`). Measured for
   this repository on 2026-11-06 with Garner's benchmark, unchanged. The recipe row below it is Garner's release
   run; on the Station this baseline ran on, his recipe measured the same or slightly more.
5. Same `inkling-2-small` vLLM image (`inkling-2-mini`), DSpark (`7` drafts), C1–C64 FULL CUDA graphs, 3-way stream
   overlap, and `160` GB300 NVFP4 experts (`384` MXFP8), with the RTX unused (`224` NVFP4 experts in pinned Grace UVA)
   against the recipe's `166` GB300 / `138` RTX / `80` Grace split (`inkling-2-small/RESULTS.md`, 2026-11-30).

DeepSeek and GLM serve 512K tokens per request (KV cache: 11.4M tokens for DeepSeek, ~680K for GLM); Inkling 2 Small
serves 262K tokens per request (275K KV tokens on the default `166/138/80` split, or 340K on `placement-mix-kv340k.json`).
The DeepSeek rows above compare the original [1017 dual-GPU measurements](deepseek-v4.1-flash/RESULTS.md)
with the [GB300-only run](glm-5.3-flash-fp8/RESULTS.md). DeepSeek used 60-second windows.
GLM and Inkling used 30-second decode windows. Each recipe gives its protocol in `RESULTS.md`.
DeepSeek is faster than GLM with the RTX for two reasons: its experts are 4-bit (MXFP4) and GLM's 8-bit (FP8), so
each GLM token reads about 1.8x the expert bytes (8 x 25.2 MB against 6 x 18.8 MB), and the DeepSeek recipe adds
29 fast-path components.

## Quick start

```bash
git clone https://github.com/tomascupr/dgx-station-recipes.git
cd dgx-station-recipes/glm-5.3-flash-fp8      # or inkling-2-small (./inkling2), or deepseek-v4.1-flash (./ds41)
./glm53 install
./glm53 up
```

Then read that recipe's `README.md`.

## Licence

MIT (see `LICENSE`), copyright 2026 Garner McCloud; `glm-5.3-flash-fp8/`, `kimi-k3.1-pro/` and `inkling-2-small/` copyright 2026 Tomas Cupr, apart from the
files a recipe's `NOTICE` credits to others. Each recipe's `NOTICE` lists the third-party code and data it includes and
their licences. `glm-5.3-flash-fp8/` follows the design of Garner's `deepseek-v4.1-flash/`.
