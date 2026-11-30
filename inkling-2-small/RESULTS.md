# Results

All numbers below were measured on the NVIDIA DGX Station on **2026-11-30** against the live checkpoint
`thinkingmachines/Inkling-2-Small` (`8361e7a31ae7e9966a49a91d3994fde618936c2b`).

## Environment

| | |
|---|---|
| Host | `dgx-karfikova`, `Linux 6.17.0-1018-nvidia-64k aarch64`, 494 GiB Grace LPDDR5X |
| GPUs | NVIDIA GB300 (`256,703 MiB`, SM 10.3) + NVIDIA RTX PRO 6000 Blackwell Max-Q (`97,887 MiB`, SM 12.0) |
| Driver | `595.58.03` |
| Image | `vllm/vllm-openai:inkling-2-mini` (`sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e`, vLLM `0.1.dev25855+g7cb5dae22`) |
| Model | `thinkingmachines/Inkling-2-Small`: 48 layers, 384 routed experts, top-8, hidden 4608, inter 2304; NVFP4 layers 0–39 (`256.29 GiB`), MXFP8 layers 40–47 (`93.97 GiB`), dense + vision (`13.01 GiB`), DSpark MTP (`3.19 GiB`) = `366.46 GiB` total |
| Serving flags | `--gpu-memory-utilization 0.98 --max-model-len 262144 --max-num-seqs 64 --max-num-batched-tokens 2048 --enable-prefix-caching --speculative-config '{"method":"dspark","num_speculative_tokens":7}' --tool-call-parser inkling --reasoning-parser inkling --enable-auto-tool-choice` |

## 1. End-to-end throughput & A/B tuning

All four runs use the exact same image, `DSpark N=7`, `262,144` max context, and `--max-num-batched-tokens 2048`.
Decode concurrency windows run `verify/decode.py` (GSM8K prompts, `T=1.0`, `top_p=0.95`, `effort=high`, 30 s measured
window after 10 s warmup). Coding runs `verify/coding.py` (~5,730-token prompt, exact 2,048 output tokens, greedy,
`effort=low`, median of 3 runs after 1 warm run).

| Config | Placement (`GB300 / RTX / Grace`) | KV cache (`262K` max) | Coding greedy (`TTFT`) | `C1` (`tok/step`) | `C4` agg (`per user`) | `C8` agg (`per user`) | `C16` agg (`per user`) | `C32` agg (`per user`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **B2: GB300 + Grace alone** (3-way overlap, C1–C64 graphs) | `160 / 0 / 224` | `335,203` tok (`21.46 GiB`) | `138.9` (`1,382 ms`) | `121.6` (`4.28`) | `190.0` (`47.5`) | `224.6` (`28.1`) | `336.1` (`21.0`) | `499.4` (`15.6`) |
| **A: GB300 + RTX + Grace** (sequential Grace, C16 graph cap) | `160 / 134 / 90` | `356,891` tok (`22.85 GiB`) | `287.5` (`651 ms`) | `261.7` (`4.49`) | `472.8` (`118.2`) | `594.7` (`74.3`) | `941.1` (`58.8`) | `271.7`* (`8.5`) |
| **B1: + 3-way stream overlap + C1–C64 FULL graphs** | `160 / 134 / 90` | `340,145` tok (`21.78 GiB`) | `297.9` (`646 ms`) | `244.5` (`4.24`) | `464.1` (`116.0`) | `670.8` (`83.9`) | `948.6` (`59.3`) | `1,350.1` (`42.2`) |
| **B3 (default): tighter GPU pack + 3-way overlap + C1–C64 graphs** | **`166 / 138 / 80`** | `275,355` tok (`17.63 GiB`) | **`303.7`** (`314.5` peak, **`605 ms`**) | **`260.3`** (`4.16`) | **`504.8`** (`126.2`) | **`714.3`** (`89.3`) | **`1,028.7`** (`64.3`) | **`1,515.5`** (`47.4`) |
| **Speedup: B1 vs B2** (same `160` GB300 budget) | `+134` RTX | same | **`2.14×`** (`2.14×` TTFT) | **`2.01×`** | **`2.44×`** | **`2.99×`** | **`2.82×`** | **`2.70×`** |
| **Speedup: B3 vs B2** (final recipe vs GB300 alone) | `166/138/80` | `1.05×` @ 262K | **`2.19×`** (`2.28×` TTFT) | **`2.14×`** | **`2.66×`** | **`3.18×`** | **`3.06×`** | **`3.03×`** |

\* In Run A, deprecated `cudagraph_capture_sizes` up to `256` capped FULL decode graphs at `C16`, causing `C32` to fall
out to eager execution. Switching to explicit `decode_cudagraph_capture_request_sizes: [1..64]` raised `C32` 5× from
`271.7` to `1,350.1` (B1) and `1,515.5 tok/s` (B3).

### Additional operating points measured on B3
- **`C64` decode:** `457.8 tok/s` aggregate (`7.2` / user, `4.47` tok/step) — `64 × 8 = 512` tokens hits the top of
  `prefill_cudagraph_capture_token_sizes` (`512`) whenever any prefill token joins the batch (see `LIMITATIONS.md`).
- **DSpark `num_speculative_tokens = 5`:** rejected at startup by vLLM (`ValueError: Inkling2 DSpark requires
  num_speculative_tokens = 7 (the checkpoint's block size - 1)`).
- **Sidecar utilization (B3):** at `C1`, RTX averages `142–150 µs` busy vs `241–256 µs` idle (hidden behind GB300 +
  Grace); at `C16`/`C32`, RTX averages `572 µs` busy vs `554 µs` idle (balanced 50/50 overlap).
- **Steady-state VRAM (B3, post-220K-needle):** RTX PRO 6000 `96,194 / 97,887 MiB` (`1.65 GiB` free), GB300
  `250,005 / 256,703 MiB` (`6.54 GiB` free).
- **Warm startup time (B3):** `14.1s` RTX sidecar load, `84.6s` GB300 weight load + Grace Humming repack, `35s` CUDA
  graph capture (`1.58 GiB`), `168s` total engine init (first cold boot adds `106s` one-time FA4 JIT warmup cached to
  `~/.inkling2/cache`).

## 2. Cold prefill scaling (B3, uncached prompts)

Distinct random filler per request, `reasoning_effort="none"`, `max_tokens=1` (plus full 220K needle prompts with `effort="low"`):

| Prompt tokens | Wall time | Effective prefill tok/s |
|---:|---:|---:|
| `8,143` (first chunk after C64) | `2.60 s` | `3,137 tok/s` |
| `32,817` | `2.44 s` | **`13,424 tok/s`** |
| `131,202` | `10.51 s` | **`12,481 tok/s`** |
| `220,263` (needle depth 10% / 50% / 90%) | `21.6 s / 19.3 s / 19.8 s` | **`10,214 / 11,384 / 11,121 tok/s`** |

## 3. Quality & parity verification (B3)

| Check | Result | Details |
|---|---|---|
| **Layer-0 live three-tier self-check** | **PASS** | Split (`166` GB300 TRT-LLM-gen + `138` RTX SM120 Triton + `80` Grace Humming UVA) vs native 384-expert layer-0 on GB300: **`cos = 0.999996`**, `rel_l2 = 0.002996`, `max_abs = 0.00195` |
| **Tool calling (`verify/tool.py`)** | **PASS** | Parsed `get_weather({"city":"Denver"})` via `--tool-call-parser inkling` |
| **GSM8K-200 (`verify/gsm8k.py`)** | **PASS (`97.5%`)** | **`195/200`**, `0` runaways, `0` errors, `92 s` total wall time at `C16` (`effort=high`, `T=0.3`, median `244` output tokens) |
| **Long-context needle (`verify/needle.py`)** | **PASS (`3/3`)** | `220,263` prompt tokens at `10%`, `50%`, `90%` depths (`effort=low`, `T=0`): exact passphrase `'violet-anchor-5817'` recovered at all 3 depths |

## 4. Routing profile skew (`routing/profile-mix-v1.json`)

Measured over 6 balanced domains (`agentic`, `tools`, `chat`, `reasoning`, `coding`, `multilingual`) with >1.08M expert
route observations per layer (`14,538` decode tokens + `120,599` prefill tokens across all 48 layers):

| Placement (`NVFP4` layers 0–39) | GB300 HBM | RTX PRO 6000 | Total on GPUs | Grace NVLink-C2C spill |
|---|---:|---:|---:|---:|
| Unprofiled sequential (`170 / 134 / 80`) | ~44.3% | ~34.9% | ~79.2% | ~20.8% |
| Profiled GB300-only (`160 / 0 / 224`) | `75.89%` dec / `71.94%` pre | `0.00%` | `75.89%` / `71.94%` | `24.11%` dec / `28.06%` pre |
| Profiled `placement-mix-kv340k.json` (`160 / 134 / 90`) | `75.62%` dec / `71.41%` pre | `19.94%` / `23.07%` | `95.56%` / `94.47%` | `4.44%` dec / `5.53%` pre |
| **Profiled `placement-mix-v1.json` (`166 / 138 / 80`)** | **`76.89%` dec / `72.81%` pre** | **`19.55%` / `22.70%`** | **`96.43%` / `95.51%`** | **`3.57%` dec / `4.49%` pre** |

*(Note: global per-layer ranking cuts Grace spill a further ~0.5% to `3.92%` on `160/134/90`, but introduces ~30 distinct
per-layer `num_experts` shapes for `HummingNVFP4Experts`, slowing cold startup by >3 min due to per-shape kernel tuning;
the default ships uniform per-layer counts for fast ~85 s loading and 13–35 s graph capture.)*

## 5. Per-layer NVFP4 kernel microbenchmark (real layer-0 weights)

Used to select the kernel backend for each hardware tier:

| Batch `M` | GB300 HBM (`TRT-LLM-gen`, 304 exp) | RTX PRO 6000 (`triton` `bmm_sm120`, 134 exp) | RTX PRO 6000 (`humming`, 134 exp) | GB300 Grace UVA (`HummingNVFP4Experts`, 80 exp) | GB300 SM10.3 `bmm_sm120` Triton *(rejected)* |
|---:|---:|---:|---:|---:|---:|
| `1` | `28.2 µs` | `29.4 µs` | `39.8 µs` | `240.3 µs` (`298 GB/s`) | `1,238 µs` |
| `6` | `116.8 µs` | `177.0 µs` | `168.2 µs` | `498.0 µs` (`324 GB/s`) | — |
| `8` | `149.7 µs` | `330.7 µs` | `304.3 µs` | `603.0 µs` (`327 GB/s`) | — |
| `16` | `241.1 µs` | `441.1 µs` | `415.9 µs` | `1,146.6 µs` (`344 GB/s`) | — |
| `64` | `509.1 µs` | `878.0 µs` | `894.3 µs` | `2,007.4 µs` (`348 GB/s`) | — |
| `512` | `871.9 µs` | `1,323.9 µs` | `1,417.6 µs` | `3,544.6 µs` (`344 GB/s`) | `58,000 µs` |
