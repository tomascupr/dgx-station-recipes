# Cached coding turns on a DGX Station

How quickly does the next turn start after a coding agent has read hundreds of files? This comparison
used one DGX Station GB300, an RTX PRO 6000, the stock `vllm/vllm-openai:v0.31.0` arm64 image and
[OpenUncensored's 1214 checkpoint](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored/tree/9b1a13fd6656c47aab4b6e0031e504b1db046ad6).
Both engines used the same weights and GPU prefix caching. For the long sessions, we set reasoning
to high, temperature to 1 and top-p to 0.95. The [short coding prompt](#short-coding-prompt) runs
with thinking off. The installer defaults to [official 1017](../RESULTS.md).

## Time to first streamed content

We simulated a coding agent reading files, then asked it to reply `READY`. All replies matched.
The first request warmed the cache for each history. We then timed 18 more requests for each 194k
history and 12 for the 392k history on each engine. In the 172-file test, the code was full of
`<` comparisons, which made the old special-token search do extra work.

| Cached history | Before | Now | Saved |
|---|---:|---:|---:|
| 178 reads, 194,393 tokens | 230 ms | 118 ms | 49% |
| 172 reads, 193,954 tokens | 369 ms | 109 ms | 70% |
| 360 reads, 391,728 tokens | 370 ms | 181 ms | 51% |

These are median times from sending the request to receiving the first token, including reasoning.
Each timed request had the server to itself and went through the same local gateway. With an empty cache,
the updated engine took 4.67 seconds at 194k and 10.22 seconds at 392k. A remote client also
has to send the prompt over the network.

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

## Short coding prompt

In a fresh chat, we asked 1214 to [rewrite a FastAPI webhook](../verify/data/fixed_prompt.txt).
On the GB300 and RTX together, the updated engine reached a median of **742 tokens/s** across eight
runs (688 to 775 tokens/s). We haven't run this checkpoint on the GB300 alone.

Send the file as one user message. Give each request a new `cache_salt` and use these settings
in the chat completion body.

```json
{
  "chat_template_kwargs": {"thinking": false},
  "temperature": 0,
  "top_p": 1,
  "max_tokens": 2048
}
```

We warmed up once with 64 output tokens. Each of the next eight requests had 2,644 input tokens,
no cache hits and 2,048 output tokens. We timed the last 2,047 tokens from the first streamed
token to the end of the stream.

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

For the cached tests, use an idle server and keep the checkpoint, settings and request path identical
for both runs. Run these commands from the recipe root on the Station. The
[verification guide](../verify/README.md) covers the CPU and GPU sampling tests.

```bash
python3 -IB verify/cached_tools.py --cases warm comparison --rounds 18 > warm.jsonl
python3 -IB verify/cached_tools.py --cases large --rounds 12 > large.jsonl
python3 -IB verify/cached_tools.py --cases code --rounds 24 > code.jsonl
```

Save each engine's files separately. Exclude trial zero and any turn that shared the engine with
other work. Check the acknowledgement, prompt size and cached token count. For speed comparisons,
match the same seeds and include only runs that reached the 2,048-token limit. The older engine in
this comparison was a development build. The original October release is a separate baseline.
