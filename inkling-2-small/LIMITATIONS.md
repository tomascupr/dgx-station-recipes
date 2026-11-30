# Limitations

What this recipe does not do, so you do not spend a day finding out.

## 1. KV cache is `275K` tokens (`17.6 GiB`), not the full `1M` native context

Inkling 2 Small natively supports 1,048,576 context, and vLLM enforces BF16 KV cache (`--kv-cache-dtype fp8` is
rejected by Inkling2 attention). In addition, Inkling 2 Small has 48 `InklingConvState` short-conv layers that reserve
`32 KiB/token/layer` (`1.5 MiB/token`) across `--max-num-batched-tokens` in-flight tokens:
- `--max-num-batched-tokens 8192` alone reserves ~26.7 GiB before any context length; setting it to **`2048`** drops
  that overhead 4× while keeping `12.5–13.4K tok/s` cold prefill.
- With the default `166/138/80` placement (`221.5 GiB` on GB300), `275,355` KV tokens fit (`1.05×` at `262,144` max
  length). For `340,145` KV tokens (`21.8 GiB`), switch to `routing/placement-mix-kv340k.json` (`160/134/90`, `-2%`
  coding / `-11%` C32).

## 2. Optimal concurrency peaks at `C32` (`1,515 tok/s`); `C64` drops

With DSpark `num_speculative_tokens = 7`, `C32` runs `32 × 8 = 256` tokens/step cleanly inside FULL CUDA graphs on both
GPUs (`1,515.5 tok/s`). At `C64` (`64 × 8 = 512` tokens/step), any batch that mixes in prefill tokens exceeds the `512`-token
prefill capture ceiling and falls out of CUDA graphs (`457.8 tok/s`). Keep steady-state concurrency at `<= 32` streams,
or increase `INKLING2_PREFILL_GRAPH_TOKENS` if you need `C48–C64`.

## 3. DSpark requires `num_speculative_tokens = 7`

The checkpoint's DSpark drafter has `block_size = 8`, and vLLM's `Inkling2DSparkModel` strictly enforces
`num_speculative_tokens == 7` (setting `5` fails at startup). To disable speculative decoding completely, set
`INKLING2_DSPARK_TOKENS=0`.

## 4. Not bit-identical to unsplit single-tier execution

Hot experts run via GB300 TRT-LLM-gen, cold experts via RTX SM120 Triton (`bmm_sm120`), and spill experts via GB300
`HummingNVFP4Experts` over pinned Grace UVA, with partial sums accumulated in bf16 across the three tiers. Live layer-0
parity against an unsplit native 384-expert layer is `cos = 0.999996` (`rel_l2 = 0.002996`, `max_abs = 0.00195`), and
end-to-end quality is verified via GSM8K-200 (`97.5%`), tool calling, and 220K needle retrieval (`3/3`), not bit
equality.

## 5. Hardware, driver, and image pin

- Built and validated for **DGX Station GB300 (SM 10.3) + RTX PRO 6000 (SM 12.0)** on `aarch64` with driver `595.58.03`.
- Requires CDI (`--device nvidia.com/gpu=<RTX_UUID>`) for the RTX PRO 6000 container and `numactl --membind=0` with
  `--cap-add IPC_LOCK --cap-add SYS_NICE` for the GB300 container.
- Pinned to `vllm/vllm-openai:inkling-2-mini` (`sha256:c2dc759f5984...`, vLLM `0.1.dev25855+g7cb5dae22`). Because
  `peer/sitecustomize.py` hooks `Inkling2DecoderLayer`, `Inkling2MoE`, and `GPUModelRunner`, a newer vLLM image should
  be re-checked with `INKLING2_SELFCHECK=1` and `./inkling2 verify`.

## 6. Text verified only

The vision encoder (`0.61 GiB`) loads and warms up cleanly, and multimodal endpoints remain enabled, but image/video
inputs were not benchmarked on this split. (Note that vLLM's DSpark drafter runs text-only draft inputs even when
multimodal embeddings are present.)

## 7. Cold-start compilation & co-existence with `ds41`

- The first start compiles FlashAttention-4 / Triton JIT keys (`~106 s`, cached in `~/.inkling2/cache/triton`). Subsequent
  warm starts take `~15 s` for the RTX sidecar and `~168 s` for GB300 weight loading + Grace Humming repacking + CUDA
  graph capture.
- `./inkling2 up` refuses to start if `ds41` or `ds41-sidecar` exists and never stops them automatically.
