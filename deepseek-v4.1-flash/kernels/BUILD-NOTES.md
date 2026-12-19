# Build notes

## Current build

The [source map](README.md) lists the prebuilt libraries and their sources. The following
dependencies changed since the October build.

| Library | Required match |
|---|---|
| `lib_seam_quant_cs16.so` | `w4-boundary/seam-quant/seam_quant_cs16.cu` accepts T = 4, 6 and 8 for `quant_producer` |
| `libw6mk.so` | `w6-moe/markov/w6mk.cu` exports ABI 5. The host wrapper, W5 kernels and [sampling overlay](../docker/overlay-sampling/README.md) use the same per-step seed rule. |
| `peer3_gb300_sm103.so` and `peer3_rtx_sm120.so` | `peer3/build.sh` builds both from `../fastpath/peer3/csrc/` for the split 128-token segment, protocol version 3 |

Use [the build procedure](../docs/BUILD-FROM-SOURCE.md) to check source paths or rebuild the set.
Compiler and JIT paths can vary across builds. Compare behaviour with the peer3 tests and the
end-to-end verification suite. Keep both peer libraries together when rolling back.

On 2026-12-19, all four libraries above were rebuilt on ARM64 without a GPU, using the
stock serving image and CUDA 13.0.88. With the peer3 sources mounted at `/w`, the AArch64
`.text` sections and GPU instructions from `cuobjdump -sass` matched the shipped binaries.
Debug paths and other metadata can still change the full file hashes.

## Historical build

On 2026-10-23 all six build scripts ran in the pinned image on a CPU-only host. This record
predates the changes above.

```text
w4-boundary   ok   libw4boundary.so
w6-moe        ok   libw6mk.so, libw6tp.so, libw6combine.so
w8-persist    ok   libw8oproj.so, libw8topkg.so
w1-attn       ok   w1_attn_ext.so
w3-preattn    ok   w3_ext.so
peer3         ok   peer3_gb300_sm103.so, peer3_rtx_sm120.so
```

`libw8topkg.so` is built with `-DW8TG_SORT=0`, matching the production binary.  The determinism variant
(`W8TG_SORT=1`) is not shipped.  The peer3 build produces both `sm_103` (GB300) and `sm_120` (RTX PRO
6000) device halves; no GPU is needed to compile either.
