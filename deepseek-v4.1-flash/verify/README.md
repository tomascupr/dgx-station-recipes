# verify

## Studio 1214 checks

Run `python3 -I -B verify/test_suffix_schedule.py` on the host for changes
between solo and shared batches. The sampling checks and image paths are
described in [the sampler overlay](../docker/overlay-sampling/README.md).

On the GB300 in the pinned image, run
`python3 -I -B verify/prefill_buckets.py fastpath/hook/fi-tune/fiset-w6pf-post1-9d3f3438.json`.
The 164-entry pin preserves all 162 earlier configurations. For the indexer
at 257 to 512 rows, the original 128 × 128 default tile tied the alternatives,
so it is now explicit. For stacked draft KV at 3073 to 3584 rows, a 256 × 192
tile in a 2 × 2 cluster reduced median kernel time at the observed 3310 rows.
It can be slower at the bottom of that range. The check verifies exact BF16
output against the original default across five row counts and three seeds
per projection. It uses synthetic data and does not load the model.

## Offline prompt parity and warm tokenization

Run `python3 -I -B verify/stream_prefix.py /model/tokenizer.json` in the pinned
image with the recipe mounted. It uses only the CPU and the tokenizer. It compares
vLLM's full-prefix stream with the bounded stream on both thinking markers,
stop strings, arbitrary byte sequences, batched updates and output deltas. It
checks the fallback when the marker is hidden, the decoder is different or the
prompt does not end at a supported marker. The reported time covers decoder
construction and the first token. See the [0.23.2 stream implementation](https://github.com/huggingface/tokenizers/blob/v0.23.2/tokenizers/src/tokenizer/mod.rs#L1062-L1099).

From the recipe root, run `uv run --with tokenizers==0.23.2 verify/tokenizer_warm.py "$DS41_MODEL_DIR/tokenizer.json"`.
This compares the original flat matcher with the grouped matcher using the selected checkpoint's token IDs.
It checks prompt text, token IDs and attention masks after assistant and tool turns, including Unicode and
embedded control spellings. Use `--repeats 0` for parity checks alone.

The default benchmark times nine paired next turns on each of three roughly 194k-token histories. One uses
the project's coding fixture. The others vary how often source code contains `<`, the shared prefix of most
control spellings. Times cover CPU rendering and tokenization with a warm segment cache. Server admission,
GPU prefill, network latency and decoding are outside the measurement.

## Server checks

On the Linux host, `bash verify/test_update.sh` from the recipe root checks that
`./ds41 update` refuses to overwrite a mounted recipe. This test substitutes
local fixtures for Git and Docker and can run while serving.

`./verify.sh` runs **nine** checks: four preflight checks and five quality/speed checks.

```bash
./verify.sh            # ~7 min: preflight + tool, needles, GSM8K-200, decode, coding
./verify.sh --quick    # ~4 min: shorter decode windows, one coding run
./verify.sh --full     # 3 coding runs
```

Each check prints PASS or FAIL. The script exits nonzero if any check fails. For the six checks in
the quick start, run `./verify.sh --skip-gsm8k --skip-decode --skip-coding` from this directory.

Preflight checks the image tag, vendored DeepGEMM base hashes, overlay targets, 48 shards, both GPUs
and the boot log. The log needs at least one `DS41_FASTPATH ACTIVE <component>` line per component,
`W6_MEGAMOE: JIT include root`, `DS41_FASTPATH peer3: finish folded into MegaMoE`, a
`Loaded N configs` line and an `A12_INSTALL_MEMORY` pass. The [boot check](preflight.sh)
rejects missing tuning entries and other fallback markers. A missing RTX PRO 6000 fails with `found only the GB300 / Fix:
install the RTX PRO 6000 (96 GB); the model does not fit in the GB300 alone.`  The quality/speed checks
use the same tolerances as the production lane: **80%** of the published decode/coding speed (the default
util is 0.95 on a dedicated machine, DS41_UTIL_DEFAULT in config/recipe.env; the references used 0.84 beside a co-tenant) and **95%** on GSM8K.

| check | reference | pass rule |
|---|---|---|
| preflight image | `vllm/vllm-openai:v0.31.0` with v0.31.0 overlay targets | image tag, DeepGEMM base hashes and targets present |
| preflight boot | ACTIVE for every component, W6 MegaMoE, peer3 finish fold, FlashInfer configs, A12 memory check | all present and no fallback |
| preflight weights | 48 shards | all 48 present |
| preflight GPUs | GB300 + RTX PRO 6000 | both visible |
| tool call | PASS | parsed `get_weather` with Denver |
| needles 200K | 3/3 at 10/50/90% | all three |
| GSM8K-200 | 196/200 (98%) | >= 95% |
| C1/C4/C8/C16 | 467 / 992 / 1369 / 1970 tok/s | >= 80% each |
| coding prompt | 724.7 tok/s | >= 80% |

## `ds41 bench --full`: the metrics suite

`ds41 bench --full` runs `bench_full.py` against the running server in one session and writes
`~/.ds41/state/bench/bench-<time>.json` (every number, plus the environment read from the running container: image,
driver, GPUs, util, rowmap, recipe commit, KV-cache tokens from the boot log) and a markdown table next to it.

| stage | shape |
|---|---|
| `fixed` | single stream, `data/fixed_prompt.txt` (~2.6K tokens), greedy, thinking off, 2,048 output tokens, 10 runs after a warm-up: output tok/s, TTFT, accepted tokens per step, steps/s (median + IQR) |
| `gsm8k_c1`, `greedy_c1` | single stream over GSM8K questions for a 60 s window after 20 s warm-up: T=1.0 thinking on, and greedy thinking off |
| `coding` | `coding.py`'s shape, 5 runs |
| `streams` | 4 / 8 / 16 / 32 streams, the `decode.py` shape: aggregate and per-stream tok/s, tokens per step |
| `prefill` | uncached ~16K / 64K / 128K-token prompts (distinct filler + `cache_salt`): TTFT and prefill tok/s |
| `capacity` | `kvfill.py`: 16 distinct ~110K-token contexts decoding 2,500 forced tokens at once plus a 500K-token needle: all running at once, preemptions, wall time |
| `quality` | GSM8K-200, the 200K needles and the tool call |

It takes about 40 minutes. `--skip STAGE,...`, `--reps`, `--conc`, `--window` and `--out DIR` adjust it
(`ds41 bench --full --help`). Tokens are counted by the server (`/metrics`), not by the client.

The references are in `published.json`; C1/C4/C8 are the 2026-10-22 production run (`prod-numbers-1021`),
C16 is the 2026-10-23 production reasoning run (`prod-c16-1023`, same temperature 1.0 / top_p 0.95 /
thinking-on sampling as `decode.py`), and the coding prompt is the 2,048-token greedy thinking-off shape.
The quality checks are the same ones the production lane used: 200K-token retrieval, GSM8K-200, a tool
call, and the coding prompt.

`DS41_IMAGE` and `DS41_MODEL_DIR` select the image and checkpoint.  The Python checks use host Python when
it is present and otherwise run inside the release image (`py.sh`), so Python is not a host requirement.

`data/gsm8k-200.jsonl` is the first 200 rows of RonanLabs' GSM8K harness (Apache-2.0; the underlying
GSM8K is MIT, OpenAI).  `data/coding_source.py` is the 1017 overlay builder used as the coding prompt.
