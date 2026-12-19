# Limitations

Unless stated otherwise, the measurements here come from the original 1017 recipe.
See [RESULTS.md](../RESULTS.md) for those runs and [cached coding turns](CACHED-TOOLS.md) for the
separate 1214 tests. Check the checkpoint, request length and cache state before comparing results.

## 1. Identical greedy requests can diverge past ~512 tokens of context

**What you see.** With thinking off and temperature zero, two runs of the same prompt can agree for
hundreds of tokens before one token changes the rest of the answer.

**Why.** This is a known characteristic of the current vLLM top-k used by the sparse indexer. For rows longer
than `top_k`, the selected indices are placed with an atomic counter (`indices[atomicAdd(&counter, 1)] = i`), so
the emitted *order* varies between runs, and boundary ties are filled in arrival order, so occasionally the *set*
varies too. Sparse MLA accumulates over that list in order, so the result differs in the last bits, and a greedy
decode flips at the next near-tie. Short rows (≤ `top_k`) take a deterministic iota path, which is why short tests
look fine and this only shows up at long context.

**How we know.** Every one of 16 late divergences across six configurations (stock, stock without MegaMoE,
stock without speculation, production, production without speculation, production without the lean fence)
started at a context between 521 and 743 tokens — never below 512. A bitwise dump of every layer slot showed all
203 slots identical on the step before the divergence, and the next step's layer-0 input differing because a
different token had been sampled. A dedicated probe found the top-k order differing in 19 of 19 calls, with the
selected set differing on tie-heavy rows.

**How to test.** A 384-token reference run matched on all 203 slots at every decode step. For long
sessions, compare task outcomes across repeated trials. The shipped indexer uses `W8TG_SORT=0`.
The alternative build with ascending rows and lowest-index ties is described in the
[kernel notes](../kernels/BUILD-NOTES.md).

Sampled output can also change across recipe revisions with the same seed. The current backport
separates random draws at different speculative steps. See the [sampling regression](../docker/overlay-sampling/README.md).

**Stock vs fast path is not bit-identical.** Measured 2026-10-23 with speculation off and identical batch shapes,
the fixed prompt set diverges from token 0/4/9. Most components are bit-identical to the kernel they replace, but
`w8oproj` (o_proj in MXFP8), `lowb_aux` (a different K summation order) and the sidecar can change
numerics. With speculation enabled, the quantized draft head can also change proposals.
Quality is validated by GSM8K-200, the needle test and the
tool call; do not expect stock-vs-fast-path equality.

## 2. Thinking mode is always sampled, never greedy

**What you see.** You send `temperature: 0` with thinking on and get a different answer each time.

**Why.** This is a deliberate policy in the serving layer (`ds41_sampling`): every thinking-mode request is
sampled at temperature 1.0 with top_p ≥ 0.95, whatever the client asks for. The DeepSeek recipe's reasoning
quality assumes sampling; greedy decoding of a long reasoning trace tends to loop.

**What to do.** If you want greedy, turn thinking off. `ds41 bench` does exactly that for its greedy row, which
is why the greedy numbers are higher (4.6–4.8 tokens per step versus 3.0–3.8). If you want the client's
temperature honoured in thinking mode, that is a policy change you make in `ds41_sampling` — it is not a bug.

## 3. First start is slow: the kernels compile

**What you see.** The first `ds41 up` takes longer than later ones, and the log shows JIT compiles. Even a warm
start is not instant: measured on a live server, **5 min 11 s** from container start to serving, of which 172 s is
loading the weights and 94 s is engine init and graph capture.

**Why.** DeepGEMM and the fast-path kernels are compiled for your exact GPU on first use. The result is cached
under `~/.ds41/state/` (and inside the container's cache directory) for the kernel source, so later starts reuse
it.

**What to do.** Nothing — it is a one-time cost. If you update the driver, expect one more slow start. If a start
seems stuck, `ds41 logs --kernel` shows the compile that is running.

## 4. Context, KV cache and concurrency are finite

* The October 1017 run reported **11,372,409 GPU KV tokens** at `DS41_UTIL=0.95`. Check the
  `GPU KV cache size` line at startup for your run. The server still caps individual requests at
  524,288 tokens by default. Long concurrent requests can queue for space.
* New installs disable host KV overflow (`DS41_OFFLOAD_GB=0`). Earlier configs can retain 120 GB.
  Engram still uses host RAM. Include the offload setting when reporting cache capacity.
* Decode speed depends on context length. The short-context decode table in `RESULTS.md` uses fewer
  than 4,000 input tokens. A cached prompt can still require substantial KV reads during generation.
* The RTX PRO 6000 handles cold experts on both paths. Peer tier v3 handles up to **128 tokens per
  MoE call**. Larger calls use the v2 b12x path on the same sidecar.
* One box, two GPUs. There is no multi-node path in this recipe.

## 5. Utilisation trades KV cache, not speed

`DS41_UTIL` (default: `DS41_UTIL_DEFAULT` in `config/recipe.env`) is the fraction of the GB300 the server may use. Raising it buys KV cache, not
throughput: decode here is bandwidth-bound, so the published tok/s numbers do not move with it. Lower it if you
share the GPU with something else — a desktop session, a second job — and expect a proportionally smaller KV
cache. `RESULTS.md` states the utilisation each number was measured at.

## 6. Comparing benchmarks

The two 16-stream passes on 2026-10-23 in [RESULTS.md](../RESULTS.md) used `DS41_UTIL=0.84`.
The 2026-10-28 release measurement used 0.95. Keep the workload, concurrency and measurement
window fixed when comparing changes. Aggregate tokens per second across several requests and
the delay before one user sees a response answer different questions.

## 7. Hardware and checkpoint scope

* The kernels and tuning target a GB300 and an RTX PRO 6000 on **aarch64 (Grace)**. The recipe
  uses a `linux/arm64` image. It does not support Hopper, an RTX 5090 or an x86 host.
* The fast paths depend on the model structure, tensor shapes and tokenizer. The installer targets
  the official 1017 checkpoint. A separate 1214 evaluation does not establish compatibility with
  other checkpoints.
