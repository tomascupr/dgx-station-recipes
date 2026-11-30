# Inkling 2 Small on DGX Station (GB300 + RTX PRO 6000)

Three-tier serving recipe for `thinkingmachines/Inkling-2-Small` (366.5 GiB native NVFP4 + MXFP8 + DSpark MTP) on an
NVIDIA **DGX Station GB300** plus an **RTX PRO 6000 (96 GB)**, with **zero vLLM source patches**:

- **GB300 (SM 10.3, 250 GiB HBM3e):** dense weights, vision encoder, DSpark MTP drafter (`3.19 GiB`), all `384/384`
  MXFP8 experts in layers 40–47 (`94.0 GiB`), and the `166` hottest NVFP4 experts per layer in layers 0–39 (`110.8 GiB`),
  using vLLM's native TRT-LLM-gen kernels + `275K` tokens (`17.6 GiB`) of BF16 KV cache (`262K` max context).
- **RTX PRO 6000 (SM 12.0, 96 GiB GDDR7):** containerized sidecar holding the next `138` NVFP4 experts per layer
  (`92.1 GiB`), served via vLLM's native SM120 Triton NVFP4 kernels (`bmm_sm120`) and per-`(layer, M)` CUDA graphs
  over a pinned `/dev/shm` channel.
- **Grace LPDDR5X (NVLink-C2C UVA):** the coldest `80` NVFP4 experts per layer (`53.4 GiB`, only **`3.57%`** of decode
  routes after 6-category routing profiling) repacked with `HummingNVFP4Experts` in `cudaHostRegister` pinned memory
  and read directly by GB300 at `300–348 GB/s` inside captured FULL CUDA graphs.

All three tiers execute **in parallel** per MoE layer inside vLLM V2 FULL CUDA graphs (GB300 HBM on the default stream,
Grace NVLink-C2C on a fork/join CUDA stream, RTX PRO 6000 overlapped over `/dev/shm`).

## Measured performance (DGX Station, 2026-11-30)

Same box, image, `DSpark` (`num_speculative_tokens=7`), C1–C64 FULL CUDA graphs, 3-way stream overlap, and `262K` max context:

| Workload | GB300 + Grace alone (`160/0/224`) | **GB300 + RTX + Grace (`166/138/80`)** | **Speedup** |
|---|---:|---:|---:|
| **Coding greedy** (5.7K in, 2,048 out, effort low) | `138.9 tok/s` (`1,382 ms` TTFT) | **`303.7 tok/s`** (`314.5` peak, **`605 ms`** TTFT) | **`2.19×` / `2.28×` TTFT** |
| **GSM8K, 1 stream** (`effort=high`, `4.2–4.5` tok/step) | `121.6 tok/s` | **`260.3 tok/s`** | **`2.14×`** |
| **4 streams** (aggregate / per user) | `190.0 tok/s` (`47.5`) | **`504.8 tok/s`** (`126.2`) | **`2.66×`** |
| **8 streams** (aggregate / per user) | `224.6 tok/s` (`28.1`) | **`714.3 tok/s`** (`89.3`) | **`3.18×`** |
| **16 streams** (aggregate / per user) | `336.1 tok/s` (`21.0`) | **`1,028.7 tok/s`** (`64.3`) | **`3.06×`** |
| **32 streams** (aggregate / per user) | `499.4 tok/s` (`15.6`) | **`1,515.5 tok/s`** (`47.4`) | **`3.03×`** |
| **Cold prefill** (`32K / 131K / 220K` tokens) | — | **`13.4K / 12.5K / 10.2K tok/s`** | — |
| **Quality gates** | — | Layer-0 `cos=0.999996`, **GSM8K-200 `97.5%`** (`195/200`), tool call **PASS**, **220K needle `3/3 PASS`** | — |

Full numbers, kernel microbenchmarks, and A/B runs: [`RESULTS.md`](RESULTS.md). Trade-offs and sharp edges: [`LIMITATIONS.md`](LIMITATIONS.md). System design: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Quick start

```bash
# 1. Run CPU checks (no GPU needed)
./inkling2 test

# 2. Point to your local checkpoint (default: /data/models/Inkling-2-Small)
mkdir -p ~/.inkling2
cp config/inkling2.env.example ~/.inkling2/config.env

# 3. Start RTX sidecar + GB300 vLLM on 127.0.0.1:30008
#    Note: refuses to start if ds41 or ds41-sidecar is present; never stops dsv41.
./inkling2 up

# 4. Run end-to-end verification (tool calling, coding, C1-C32 decode, GSM8K-200, 200K needle)
./inkling2 verify          # or: ./inkling2 verify --quick

# 5. Inspect logs / status / stop
./inkling2 status
./inkling2 logs inkling2
./inkling2 logs inkling2-sidecar
./inkling2 down
```

### Higher KV capacity preset (`340K` KV tokens)

The default placement (`routing/placement-mix-v1.json`, `166/138/80`) prioritizes peak decode speed with `275,355` KV
cache tokens (`17.6 GiB`). If you want more concurrent long contexts (`340,145` KV tokens / `21.8 GiB`, `297.9 tok/s`
coding, `1,350.1 tok/s` C32), set:

```bash
INKLING2_PLACEMENT="$(pwd)/routing/placement-mix-kv340k.json" ./inkling2 up
```

### Re-planning from a custom routing profile

```bash
./inkling2 plan \
  --index /data/models/Inkling-2-Small/model.safetensors.index.json \
  --headers-dir /data/models/Inkling-2-Small \
  --profile routing/profile-mix-v1.json \
  --decode-weight 0.7 \
  --out ~/.inkling2/placement.json
```
