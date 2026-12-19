# Cached coding turns on a DGX Station

How quickly does the next turn start after a coding agent has read hundreds of files? This comparison
used one DGX Station GB300, an RTX PRO 6000, the stock `vllm/vllm-openai:v0.31.0` arm64 image and
[OpenUncensored's 1214 checkpoint](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored/tree/9b1a13fd6656c47aab4b6e0031e504b1db046ad6).
The two engines used the same weights, high effort, temperature 1, top-p 0.95 and GPU prefix caching.
The installer continues to download the official 1017 model by default. See the [original measurements](../RESULTS.md)
for that model.

## Time to first streamed content

The test sends a synthetic history of file reads and asks for a short acknowledgement. Each prompt shape
gets a fresh cache salt. The first request warms the history. The table gives medians of isolated warm
requests through the same local HTTP path, including a local recording gateway. Timing starts at request
submission and stops on the first nonempty streamed delta, including reasoning. All acknowledgements passed.

| Input | Runs per version | Before | Updated | Reduction |
|---|---:|---:|---:|---:|
| 178 reads, 194,393 tokens | 18 | 230 ms | 118 ms | 49% |
| 172 reads of comparison-heavy code, 193,954 tokens | 18 | 369 ms | 109 ms | 70% |
| 360 reads, 391,728 tokens | 12 | 370 ms | 181 ms | 51% |

The cold requests on the updated engine took 4.67 seconds at 194k and 10.22 seconds at 392k.
A cache miss still requires full prefill. Network transfer and the coding client's own work can add delay.

The starting point already had the multi-stream graph fix, the wider peer protocol, an MXFP4 draft
head, adaptive draft counts and host KV overflow disabled. Both versions use the BF16 target head.
The December changes correct sampling, bound draft lengths when a batch drains, add two missing prefill
tuning entries, group special tokens by prefix and shorten initialization of the output decoder.
All prompt tokens still go to the model.

In CPU checks on the Station, matching and rendering a warm 194,438-token history fell from
39.24 to 17.01 ms. On a separate 194,393-token prompt, initializing the decoder through its first token
fell from 54.31 to 0.03 ms. The latter uses a visible final thinking marker with the pinned ByteLevel
decoder. Other endings keep the full prefix. These checks time individual operations that can overlap.

## Sustained generation

The coding test uses 197,014 input tokens and 2,048 output tokens. Each of 24 seeds ran once on each
engine. All runs used the prefix cache. Tokens include reasoning, and a capped response may end before
the final answer. The score for a coding task requires separate tests of the finished answer.

| Median | Before | Updated |
|---|---:|---:|
| First streamed content | 222 ms | 109 ms |
| Decode after first token | 505 tokens/s | 501 tokens/s |
| End-to-end throughput | 479 tokens/s | 488 tokens/s |

The mean within-seed change in decode speed was −1.24%. A 95% bootstrap interval over the 24 pairs
ran from −3.58% to +1.08%. The test found no clear sustained speed gain. Sampling can change which
tokens are generated and how many drafts are accepted, even when the seed is the same.

## Correctness

A [GPU regression](../verify/step_seed.py) repeatedly samples a distribution whose second token should
take a particular value half the time. The unmodified verifier produced that value 41.87% of the time
over 32,768 trials. The updated verifier measured 49.89%. The
[CPU example](../verify/step_seed_cpu.py) shows how a missing step in the random seed changes the
probability. The [sampling overlay](../docker/overlay-sampling/README.md) describes the two vLLM
backports and the matching fused draft kernels.

Both serving configurations scored 195/200 on GSM8K and passed 48/48 mixed math and tool requests.
These small samples can catch obvious regressions. They do not measure a general accuracy improvement.

## Repeat the checks

Use an idle server and keep the checkpoint, settings and request path identical for both runs.
Run from the recipe root on the Station. The [verification guide](../verify/README.md) covers the
CPU and GPU regressions.

```bash
python3 -IB verify/cached_tools.py --cases warm comparison --rounds 18 > warm.jsonl
python3 -IB verify/cached_tools.py --cases large --rounds 12 > large.jsonl
python3 -IB verify/cached_tools.py --cases code --rounds 24 > code.jsonl
```

Save each engine's files separately. Exclude trial zero and any turn that shared the engine with
other work. Check the acknowledgement, prompt size and cached token count. For speed comparisons,
match the same seeds and include only runs that reached the 2,048-token limit. The older engine in
this comparison was a development build. The original October release is a separate baseline.
