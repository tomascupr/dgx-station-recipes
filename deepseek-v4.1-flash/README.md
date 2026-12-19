# DeepSeek V4.1 Flash on a DGX Station GB300 and RTX PRO 6000

This recipe serves an authenticated OpenAI-compatible endpoint. The GB300 runs the most frequently
used experts. An RTX PRO 6000 runs the remaining experts while the GB300 works on the same tokens.
The default context limit is **524,288 tokens** per request.

This fork updates [Garner McCloud's engine](https://github.com/garnermccloud/dgx-station-recipes)
with corrected speculative sampling, multi-request graph dispatch and faster processing of cached tool
histories. In the [December comparison](docs/CACHED-TOOLS.md), a cached 194k-token tool turn started
streaming in **118 ms**, down from **230 ms**. Sustained generation on a longer coding reply stayed
near **500 tokens/s**. Both measurements used the same 1214 checkpoint throughout.

## Quick start

```bash
git clone https://github.com/tomascupr/dgx-station-recipes.git
cd dgx-station-recipes/deepseek-v4.1-flash
./ds41 install
./ds41 up
./ds41 verify --skip-gsm8k --skip-decode --skip-coding
```

By default, `install` downloads [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
and pulls the stock `vllm/vllm-openai:v0.31.0` image. Allow time for the weight download and about
15 minutes for a first boot with cold kernel caches. The server mounts the frontend, decoder and
[sampling overlays](docker/overlay-sampling/README.md), kernels and hook files read-only from this checkout.

Send a short request once `./ds41 status` reports a healthy endpoint. This example reads the key from
the file created during installation.

```bash
printf 'Authorization: Bearer %s\n' "$(cat ~/.ds41/api-key)" |
  curl -fsS http://localhost:30003/v1/chat/completions \
    -H @- -H 'Content-Type: application/json' \
    -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Explain a KV cache in two sentences."}],"reasoning_effort":"none","max_tokens":128}'
```

## What you get

| | |
|---|---|
| Model | DeepSeek-V4.1-Flash-1017: MXFP4 routed experts, FP8 dense weights, FP8 Engram tables in host memory, NVFP4 compressed KV cache (`nvfp4_ds_mla`: MXFP8 sliding window + NVFP4 compressed) |
| Endpoint | OpenAI-compatible `http://localhost:30003/v1` (`/chat/completions`, `/completions`, `/models`) |
| Speculative decoding | DSpark verifies 3, 5 or 7 drafts for a single request. A long copied passage can use up to 31. |
| Default sampling | High reasoning effort, temperature 1.0, top-p 0.95 |
| Original 1017 results | [Full protocol](RESULTS.md) for greedy coding, sampled reasoning, prefill and concurrent streams |
| 1214 engineering checks | [Cached tool turns](docs/CACHED-TOOLS.md), seeded generation and sampler correctness |

## Requirements

**Hardware**

* **GB300** with 252 GiB of usable HBM3e, 256 GB nominal (the dense weights, the hot experts, attention and the
  KV cache live here).
* **RTX PRO 6000 Blackwell** with 96 GB GDDR7 — **required.** It holds the cold experts (~87 GiB of them); the
  GB300 loads 198.6 GiB and has 252 GiB, so the model does not fit without the sidecar.
* **Host RAM**. The Station has about 496 GB. Two FP8 Engram tables use about 188 GiB of pinned host memory.
  The default keeps the KV cache on the GPU. Older configurations may still reserve 120 GB for host KV overflow.
* **Disk: 700 GB free NVMe.** The container image is ~34 GB and the weights are 476 GB, plus scratch for the
  kernel cache and the CUDA graphs.
* One machine, no networking between machines. The two GPUs talk over PCIe inside the box.

**Software**

* NVIDIA driver **595.58.03** or newer (CUDA 13.0 runtime ships in the image; you do not install CUDA yourself).
* Docker with the **NVIDIA Container Toolkit** (`docker run --gpus all nvidia-smi` must work).
* Linux **aarch64** (Grace) — what a DGX Station GB300 runs. Nothing else: no Python, no CUDA toolkit, no
  compilers on the host.

`./ds41 install` checks every one of these before it downloads anything, and tells you the exact fix if one is
missing. Example of what it prints when something is wrong:

```
GB300 ....................... PASS
RTX ......................... FAIL
      found only the GB300 / Fix: install the RTX PRO 6000 (96 GB); the model does not fit in the GB300 alone.
```

## Everyday commands

| command | what it does |
|---|---|
| `./ds41 up` | start the server (zero config; auto-detects both GPUs) |
| `./ds41 down` | stop/remove both containers and return `~/.ds41/state` to you (always safe to run) |
| `./ds41 status` | one screen: health, endpoint, sample curl, GPU memory, uptime |
| `./ds41 verify` | run all nine checks, including GSM8K, parallel decode and coding. Use an idle server |
| `./ds41 bench` | quick speed check; `--full` runs the whole published suite in one session (~40 min) and writes JSON plus a markdown table |
| `./ds41 logs` | follow the server log (`--boot` for the last start, `--kernel` for the JIT) |
| `./ds41 update` | after `./ds41 down`, pull the recipe and official image, keeping your config |
| `./ds41 install` | safe to re-run at any time; it resumes where it stopped |
| `./ds41 uninstall [--weights]` | asks first; stops containers, fixes state ownership, removes `~/.ds41` (keeps weights that live inside it); weights are deleted only with `--weights` and typing the full path |

Run `./ds41 down` before updating an existing checkout. The containers read code and kernels directly
from the tree. After `./ds41 update`, run `./ds41 install --no-model` and `./ds41 up`.
Check [the configured paths](serve/README.md) if you moved the checkout.

The quick start runs six checks with `./ds41 verify --skip-gsm8k --skip-decode --skip-coding`.
It checks the image, weights, GPUs and boot log, then makes a tool call and checks three needles
at about 174k tokens. With no flags, `./ds41 verify` also runs GSM8K-200, a decode benchmark with
up to 16 simultaneous requests and one coding run. `--full` repeats the coding test three times.

```
preflight image PASS (vllm/vllm-openai:v0.31.0; DeepGEMM base hashes; overlay targets)
preflight weights PASS (48 shards)
preflight GPUs PASS (GB300 + RTX PRO 6000)
preflight boot PASS (all components ACTIVE; W6 MegaMoE; peer3 finish fold; FlashInfer configs loaded; memory guard PASS; no fallback lines)
tool call PASS [('get_weather', '{"city": "Denver"}')]
needle depth=10% prompt_tokens=173517 time=9s PASS reply='violet-anchor-5817'
needle depth=50% prompt_tokens=173517 time=7s PASS reply='violet-anchor-5817'
needle depth=90% prompt_tokens=173517 time=4s PASS reply='violet-anchor-5817'
needle 3/3
== 6 PASS, 0 FAIL
```

## Original 1017 performance

These historical results come from one `./ds41 bench --full` session on 2026-10-28 using the official
1017 weights, driver 595.58.03, image `vllm/vllm-openai:v0.31.0`, `DS41_UTIL=0.95` and the h255 rowmap.
They predate the December changes. Medians include the interquartile range when available.
Tokens per step counts the tokens committed in each round of speculative decoding.

**Single stream**

| shape | output tok/s | time to first token | tokens/step | steps/s |
|---|---|---|---|---|
| fixed coding prompt (~2.6K in, 2,048 out, greedy, thinking off; 10 runs) | 734 (703–751) | 138 ms | 5.43 | 135.4 |
| coding prompt (~4.4K in, 2,048 out, greedy, thinking off; 5 runs) | 796 (792–797) | 138 ms | 6.31 | 126.1 |
| GSM8K, temperature 1.0, thinking on (60 s) | 501 | — | 3.83 | — |
| GSM8K, greedy, thinking off (60 s) | 589 | — | 4.70 | — |

**Many streams** (GSM8K, temperature 1.0, thinking on, 60 s each)

| streams | aggregate tok/s | per stream | tokens/step |
|---|---|---|---|
| 4 | 983 | 246 | 3.70 |
| 8 | 1,373 | 172 | 3.05 |
| 16 | 1,936 | 121 | 3.07 |
| 32 | 2,524 | 79 | 3.05 |

**Prefill** (uncached prompts)

| prompt | time to first token | prefill tok/s |
|---|---|---|
| ~14K tokens | 0.39 s | ~37K |
| ~57K tokens | 1.43 s | ~40K |
| ~114K tokens | 2.97 s | ~38K |

**Long context and many agents.** The GPU KV cache holds **11.4 million tokens** (up to 512K per request).
Sixteen distinct ~110K-token contexts decoding 2,500 tokens each, plus a ~434K-token needle request, used 12 %
of it with no preemptions, and every answer was correct.

The fixed prompt is the coding task from Fraser Price's BRRR bench, repeated ten times, so single-stream numbers
can be read against that bench's (see `NOTICE`).

**What moves the numbers**, in order: how many drafted tokens the content lets each step accept (about 3 on
sampled reasoning at many streams, 6+ on code), how many streams are in flight, and whether the prompt hits
the prefix cache. Expect a few percent of run-to-run spread on single-stream numbers; acceptance varies more
than step time.

[RESULTS.md](RESULTS.md) gives the full historical protocol. Run `./ds41 bench --full` for current
figures on your own hardware, or use the [cached tool checks](docs/CACHED-TOOLS.md) to time warm histories.

## Quality and repeatability

The original 1017 run passed 196 of 200 GSM8K questions, the tool check and all three retrieval depths
on a 173,517-token prompt. The December 1214 comparison passed 195 of 200 on **both** engines.
The dedicated [sampling regression](verify/README.md) measures bias using known probabilities.
Passing that test alone cannot establish that the model will solve more coding tasks.

Some kernels change floating-point reduction order or precision. Beyond about 512 tokens, top-k ties can
also cause repeated greedy requests to diverge even on the same configuration. See
[limitations](docs/LIMITATIONS.md) and [kernel details](docs/ARCHITECTURE.md).
Keep the W5 and W6 code, ABI 5 library, verifier and sampler overlays together when upgrading.

## Configuration

Fresh installs use the defaults below. `./ds41 install` preserves existing values in
`~/.ds41/config.env`. Check the model, runtime directories and `DS41_OFFLOAD_GB` before restarting
an older installation. Keep one checkout for all component paths. The old 120 GB host cache is
optional and can be disabled by setting `DS41_OFFLOAD_GB=0`.

```bash
# Example settings for ~/.ds41/config.env
DS41_PORT=30003
DS41_UTIL=0.95
DS41_GPU_RESERVE_MIB=0
DS41_MAXLEN=524288
DS41_OFFLOAD_GB=0
```

If you already have complete weights, set `DS41_MODEL_DIR` before installation. Verify the revision
yourself. The installer checks for a config, an index and at least 48 shards. Use a separate model
directory and cache when changing checkpoints. The [example configuration](config/ds41.env.example)
documents operator settings. The kernel components, rowmap and tuning file are pinned in
[recipe.env](config/recipe.env).

## If something goes wrong

| symptom | what to do |
|---|---|
| `install` stops at a preflight check | it prints the exact fix; nothing has been downloaded yet |
| the first `up` takes longer than later ones | the kernels compile once and are cached; with cold caches the first boot to healthy is ~15 min (~9 min after that), and later boots reuse the caches in `~/.ds41/state` |
| `status` says unhealthy | `./ds41 logs --boot`, then `./ds41 verify` |
| out of memory on start | something else is using the GB300; `./ds41 status` shows who, `nvidia-smi` shows what |
| want to rule the fast paths out | not a runtime option: the release ships one fixed recipe (`config/recipe.env`). Run `./ds41 verify` first. |

Nothing is left half-started: `./ds41 down` always cleans up, `./ds41 uninstall` removes the runtime and returns
the state tree to you, and `./ds41 install` can be re-run at any point.

## Further reading

* [Architecture](docs/ARCHITECTURE.md) covers the peer tier, fast paths and MegaMoE fork.
* [Limitations](docs/LIMITATIONS.md) covers determinism and sampling in thinking mode.
* [Experiments that did not help](docs/WHAT-DID-NOT-WORK.md) records measured regressions.
* [Rebuilding kernels](docs/BUILD-FROM-SOURCE.md) explains how to work with the stock serving image.
* [Original measurements](RESULTS.md), [November draft-length comparison](docs/BENCH-DSPARK-2026-11-14.md)
  and [December cached coding checks](docs/CACHED-TOOLS.md) cover different workloads.
* [Acknowledgements](ACKNOWLEDGEMENTS.md) and the [original model card](hf/MODEL_CARD.md) cover provenance.

## Licence

The recipe, scripts and documentation in this repo are released under the MIT licence (see `LICENSE`).
The model weights are DeepSeek's, released under the MIT licence — this repo downloads them from the
official release and does not redistribute them. Third-party components keep their own licences; see
`NOTICE`.
