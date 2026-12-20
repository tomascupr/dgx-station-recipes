# Peer tier v3 on the GB300 and RTX PRO 6000

The GB300 runs hot experts while the RTX handles cold experts. For MoE calls of up to **128 tokens**,
a persistent RTX kernel polls a shared memory segment, reads b12x's prepared FP4 weights in place
and writes the cold rows back. Larger calls use the v2 b12x path in the same sidecar process.
`T` counts tokens in one MoE call.

Both prebuilt libraries use **protocol version 3**. The GB300 and RTX must run matching builds.
The earlier 64-token build used protocol version 2. Upgrade or roll back both containers together.

## Files
| path | what |
|---|---|
| `csrc/peer3_proto.cuh` | segment layout, tag format, PTX helpers |
| `csrc/peer3_gb300.cuh`, `.cu` | GB300 device stages and standalone graph-safe kernels |
| `csrc/peer3_rtx.cuh`, `peer3_rtx_kernel.cuh`, `peer3_rtx.cu` | the RTX persistent kernel and its launcher |
| `py/peer3_ext.py`, `py/peer3_seg.py` | extension loader (prebuilt .so or JIT) and the shared segment |
| `py/peer3_stats.py` | per-call statistics: the sidecar's fold of the stats ring, and a read-only `live` / `show` CLI |
| `sidecar/peer_server3.py` | the sidecar: upstream peer_server2's b12x v2 server plus the v3 kernel |
| [../fastpath_peer3.py](../fastpath_peer3.py) | fastpath component `peer3` for the GB300 |
| `prebuilt/` | `peer3_gb300_sm103.so`, `peer3_rtx_sm120.so`, built in the production image |
| `tests/` | exactness and protocol tests, benchmarks |

`csrc/peer3_gb300.cuh` contents:
- **For W4 / W8 to call directly:** `split_routes`, `send_token_warp` / `send_token_cta`, `wait_done`, `add_row`, `advance`;
  statistics only: `post_route_ids`, `post_prev_wait`.
- **Standalone kernels:** `send` (grid T) and `finish` (grid T, optionally a PDL dependent of MegaMoE).

## Shared memory protocol

Both processes map and pin `/dev/shm/vllm_peer_tier3`. The [layout](csrc/peer3_proto.cuh) keeps
the first 64 rows and the statistics ring at their original offsets for the W4 and MegaMoE kernels.
An extra region after the ring holds rows 64–127. The sidecar writes `kProtoVersion` at offset 64.
The GB300 checks it on the first call and fails after 120 seconds by default if the versions differ.

The GB300 writes each cold token's MXFP8 activation and route weights, then publishes its 16-bit
tag and six 8-bit expert IDs with a system-scope release. The tag holds a 4-bit counter, a 6-bit
layer and the low six bits of `T - 1`. For T above 64 the sender also stores the tag and full
length at byte 56 of record zero. The RTX validates the tag before using this extended length
and clears the field before acknowledging the call.

### RTX execution
- CTA 0 polls slot 0, reads the T words and lists the cold rows, then releases the call to the grid.
- Every CTA builds the same plan from the T words, in a warp-parallel and deterministic pass.
- Tail CTAs stage the MXFP8 rows.
- FC1 items are (expert, 256-channel tile pair, K slice). FC2 items are (expert, 256-column tile, K slice); they run from the far end of the grid, so CTAs without FC1 work stream FC2 at once.
- Weights are whole 16 KB tiles of b12x's prepared layout, loaded with `cp.async.bulk` (CTA-local form) and an mbarrier ring.
- Math is SM120 block-scaled QMMA (`mma.sync kind::mxf8f6f4.block_scale` m16n8k32, e2m1 x e4m3, UE8M0 per 32, fp32 accumulate).
- The last K slice of a tile pair runs MegaMoE's SwiGLU and MXFP8 epilogue.
- The last item of a column tile sums its K slices in order, rounds each (token, slot) to bf16, and adds the token's cold slots in top-k order in fp32 (MegaMoE's combine). It writes bf16 rows to the segment.
- The 20 column finalizers count down; the last one releases `done = tag`.

### GB300 finish

For T up to 64, eligible calls fold the cold-row addition into MegaMoE. Calls with 65–128 rows use
the standalone finish kernel. With `PEER3_PDL=1` the finish can wait for `done == tag` and read
the returned rows before `griddepcontrol.wait`. It waits for MegaMoE before adding them.

For eligible small calls W4 enables `COPY_AHEAD`. The sidecar advertises `kCapReady` at offset 1160.
The W4 router arms the ready word at offset 1152, and the RTX sets it after publishing the done tag.
That lets the GB300 begin copying cold rows to device memory while MegaMoE runs.

### Statistics, parking and prefetch

The statistics ring holds 32,768 records of 32 bytes. Each carries the full current call width,
counts of rows, pairs and distinct experts, RTX busy time and any forwarded wait for the previous
call. The previous tag stores only six width bits. Waits for 65–128 rows can therefore appear in
the 1–64 bins. The current call counts and busy times use the full width.

The sidecar writes `peer3_stats.json` in its stats directory. From this directory use
`python3 py/peer3_stats.py show <file>` to read a dump or `python3 py/peer3_stats.py live`
to sample the mapped segment read-only. The persistent kernel parks after two idle seconds by
default and the sidecar relaunches it on demand.

The launcher sets `PEER3_PREFETCH_K=4`. The kernel accepts 0–8 and defaults to 0 when run
without the launcher. After publishing the done tag, CTAs 1..G-1 prefetch the next layer's k most
popular cold experts into the 128 MB L2 with `cp.async.bulk.prefetch.L2`. CTA 0 counts calls
touching each cold expert per layer, halves the counts every 1024 calls and keeps the top eight.
Prefetch stops early if the next call has already been released.

## Historical checks through 64 tokens

These are results from the earlier 64-token implementation. They cover the tested peer kernels
in isolation. They do not measure the added 65–128 row region or end-to-end generation.

The v3 kernel uses a fixed reduction order. The original tests found identical output across
replays and relaunches for a fixed call and grid size.

At T=6 with 2, 4 and 6 distinct experts, prefetching four experts reduced times from
48.6, 68.0 and 93.1 µs to 41.3, 49.5 and 79.4 µs respectively. This test favored popular
experts and evicted the next layer's weights from L2 before each prefetch.

### Exactness
**v3 against the fp64 reference of the MegaMoE/checkpoint recipe** (`tests/ref.py`: bf16 gate/up, clamp 10, route weight before FC2, MXFP8 intermediate with MegaMoE's UE8M0 rule, bf16 per-slot outputs, fp32 top-k-order combine, bf16):
- 99.999% of bf16 elements are bit-equal. The rest are off by 1 bf16 ulp from fp32 accumulation order. Max abs is 2e-3 at T=64.
- Coverage: all cross-GPU shapes, T = 1..64, and the A2000 logic tests.

**The send:** bit-identical to production's `peer_fused2.route_send2` on 60 cases (layers 0/10/39, T = 1..64, int64 and int32 ids). This covers hot ids, flags, MXFP8 rows, cold ids and weights.

**Production b12x on the same inputs** (production's race configs forced):
- Against the same fp64 recipe: 3.8% rms error, cosine 0.99929, 5% of bf16 elements equal.
- Replay-to-replay: M=1 is deterministic. At M>=2 it differs by 0.9% rms between replays, from unordered bf16 atomics.
- The v3 reduction removed this source of noise in the tested shapes.

### Cross-GPU timing on RTX PRO 6000 and GB300
Weights are streamed from DRAM: 16 rotating experts, a 300 MB working set larger than the RTX L2. Each figure is the GPU time of graph-replayed `[send, finish]` on the GB300 (publish, RTX work, acknowledgement, add).
- **v3 round trip:** about 23.5 + 11.9 us per distinct cold expert, from 1.6 TB/s weight streaming. 1 expert is 35.4 us, 2 is 50.8, 4 is 71.1.
- **b12x for comparison**, graph replay + sync only, without the poll, detect or ack overhead: 2 experts 71 us, 3 experts 85, 4 experts 97, 7 experts 132.

GB300 cost inside a serving graph:

| | per layer |
|---|---|
| peer3 send | 3.4-5.0 us (T=1..64) |
| production route_send2 | 5.5-6.1 us |
| send + finish with an instantly available acknowledgement | 9.7-12.4 us |

## Launch and rebuild

From the recipe root use `./ds41 up` and `./ds41 verify`. The [launcher](../../serve/serve.sh)
starts the RTX sidecar first with eager CUDA module loading, mounts the peer libraries read-only
and sets the two processes up to share the segment. Stop both with `./ds41 down` before changing
versions. For a rebuild, [kernels/peer3/build.sh](../../kernels/peer3/build.sh) compiles both
libraries from this directory's `csrc/`. See the [build procedure](../../docs/BUILD-FROM-SOURCE.md).

The standalone `PEER3_ONLY=1` test server and CPU reference checks require a separate
`fastpath/b12x-spec/spec.py` fixture. It is absent from this repository. Ordinary serving
and `./ds41 verify` use the bundled b12x code and do not require that fixture.

## Rules for anything that runs a persistent kernel (learned here)
- **Module loads.** CUDA's lazy loading, and any runtime module load (Triton JIT, CuTe JIT), stalls behind a spinning kernel. So does a device-wide synchronize; torch's graph capture does one. Preload modules, capture graphs and compile kernels before starting the kernel, or stop it first. The sidecar stops the v3 kernel before any b12x or CUDA work.
- **Cluster-scoped PTX on sm_120.** `cp.async.bulk.shared::cluster` and `fence.mbarrier_init.release.cluster` made a plain launch reserve about 3.75 GB of device memory, or fail with out-of-memory. Use `.shared::cta` and `fence.proxy.async.shared::cta`.
- **No stack frame.** No printf and no dynamically indexed local arrays; check STACK:0 with `cuobjdump --dump-resource-usage`.
