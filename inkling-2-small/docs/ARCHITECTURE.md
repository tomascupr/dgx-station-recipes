# Architecture: Inkling 2 Small Three-Tier Split on DGX Station

`thinkingmachines/Inkling-2-Small` is a 48-layer hybrid MoE model (`384` routed experts, top-8, hidden `4608`, inter
`2304`, `366.46 GiB` total) whose layers split cleanly into two quantization regimes:
- **Layers 0–39 (NVFP4):** `256.29 GiB` (`17,915,912` bytes/expert/layer = `0.667 GiB` per expert across 40 layers)
- **Layers 40–47 (MXFP8):** `93.97 GiB` (`32,845,824` bytes/expert/layer = `0.245 GiB` per expert across 8 layers)
- **Non-expert weights:** `13.01 GiB` dense + vision, plus `3.19 GiB` BF16 DSpark MTP drafter (`mtp.safetensors`)

Because `366.46 GiB` exceeds the GB300's `250 GiB` HBM3e by `>116 GiB`, this recipe splits the 40 NVFP4 MoE layers
across all three memory tiers of the DGX Station with **zero edits to vLLM source files**.

## 1. Three-Tier Placement & Permutation

All 8 MXFP8 layers (`93.97 GiB`) remain 100% stock vLLM on the GB300. Each of the 40 NVFP4 layers is partitioned into
three contiguous expert ID ranges by permuting `gate.weight` and `gate.bias` at load time using the 6-category routing
profile (`routing/profile-mix-v1.json`):

```
Permuted expert IDs [0 .. 384) per NVFP4 layer:
  [0 .. 166)    GB300 HBM3e (hot,  76.89% dec) -> vLLM TRT-LLM-gen NVFP4 bmm
  [166 .. 304)  RTX PRO 6000 (cold, 19.55% dec) -> Sidecar SM120 Triton bmm_sm120
  [304 .. 384)  Grace LPDDR5X (spill, 3.57% dec) -> HummingNVFP4Experts over pinned UVA
```

## 2. Two-Container IPC (`peer/channel.py` & `peer/sidecar.py`)

On DGX Station, a single CUDA process sees either the GB300 or the RTX PRO 6000, never both. Two containers communicate
through one `cudaHostRegister(portable|mapped)` shared-memory segment (`/dev/shm/inkling2-peer`, 4096-byte aligned):

- **Header (`int64[64]`):** `REQ` sequence counter, `LAYER`, token count `M`, `PAD_FLAG`, `RESP` sequence counter,
  `READY` (`0x5EED`), and `ERR`.
- **Payloads:** `pad: uint8[8192]`, `x: bf16[8192, 4608]` (GB300 → RTX), `y: bf16[8192, 4608]` (RTX → GB300).
- **Zero host synchronization on GB300:** `GB300Side.send()` launches `_send_kernel` + `_publish_kernel` (system-scope
  release atomic write to `REQ`); `GB300Side.wait_add()` launches `_wait_kernel` (system-scope acquire spin on `RESP`)
  followed by `out.add_(y[:m])`. Every launch captures cleanly into vLLM V2 FULL CUDA graphs.
- **Restart handshake:** when `inkling2` restarts, `GB300Side.__init__` writes `REQ=0, RESP=-1`; the sidecar resets
  `last=0, RESP=0` so `inkling2` can restart without reloading the 92 GiB sidecar.
- **Sidecar CUDA graphs:** `peer/sidecar.py` holds each split layer's permuted router gate (`140 MiB` total) plus cold
  NVFP4 weights (`92.1 GiB`), captures per-`(layer, M, has_pad)` CUDA graphs for `M ∈ [1..512]`, and polls `REQ` in a
  tight loop.

## 3. Pinned-Grace NVLink-C2C Spill (`peer/grace_moe.py`)

Stock `bmm_sm120` Triton `tl.dot_scaled` falls back to slow software emulation on SM 10.3 (`1,238 µs` at M=1, `58 ms` at
M=512), and TMA-based TRT-LLM-gen kernels cannot read host-pinned memory directly. Instead, `GraceNVFP4Tier` repacks
each split layer's coldest 80 NVFP4 experts at load time with vLLM's native `HummingNVFP4Experts`, then copies the
repacked `weight` and `weight_scale` tensors into page-aligned anonymous `mmap` regions pinned with
`cudaHostRegister(portable|mapped)`. The GB300 executes `HummingNVFP4Experts.bmm` directly over NVLink-C2C UVA at
`300–348 GB/s` with zero staging copies, zero host synchronization, and full CUDA-graph compatibility.

## 4. Three-Way Parallel Execution (`peer/sitecustomize.py`)

Loaded via `PYTHONPATH=/w/peer`, `sitecustomize.py` installs a `sys.meta_path` import hook patching
`Inkling2DecoderLayer`, `Inkling2MoE`, and `GPUModelRunner.load_model`:

```
Inkling2MoE.forward(x) on split layer l (inside captured vLLM FULL CUDA graph):
  1. Default stream: ch.send(x, l, is_padding)  ──▶  RTX PRO 6000 runs cold [166..304)
  2. Fork event e_start ──▶ grace_stream runs GraceNVFP4Tier [304..384) over NVLink-C2C
  3. Default stream simultaneously runs GB300 hot TRT-LLM-gen [0..166) from HBM3e
  4. Default stream waits e_done, adds grace_out, calls ch.wait_add(out)
```

Because GB300 HBM3e, Grace NVLink-C2C, and RTX PRO 6000 GDDR7 are three independent memory fabrics, overlapping them
inside the captured CUDA graph hides both GB300 hot execution and RTX execution behind the dominant tier (`+13%` at C8,
`303.7 tok/s` greedy coding, `1,515.5 tok/s` at C32).

## 5. Hybrid Attention & Short-Conv KV Sizing

Inkling 2 Small combines 8 full-attention layers, 40 sliding-window (`1024`) attention layers, and 48 `InklingConvState`
short-conv layers (`32 KiB/token/layer` = `1.5 MiB/token` across all 48 layers). Because vLLM's `SlidingWindowManager`
reserves in-flight blocks for `--max-num-batched-tokens`, setting `--max-num-batched-tokens 2048` instead of `8192`
reclaims `~20 GiB` of HBM for full-attention KV cache (`275K` KV tokens at `166/138/80` or `340K` at `160/134/90`).
