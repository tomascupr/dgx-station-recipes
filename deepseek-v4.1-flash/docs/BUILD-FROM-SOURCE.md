# Rebuilding the native kernels

The normal install uses the prebuilt libraries in `fastpath/`. `./ds41 install` pulls the stock
`vllm/vllm-openai:v0.31.0` image. At startup the launcher mounts the [three overlays](../docker/README.md)
and the matching code and assets from this checkout read-only.

For development, use a separate checkout on a Linux arm64 host. Run the following from the recipe
directory. The dry run resolves all source paths locally. The full build uses Docker and the same
image, requires no GPU and replaces the prebuilt libraries in that checkout.

```bash
DRY_RUN=1 ./kernels/build_all.sh
./kernels/build_all.sh
```

Keep the W4 seam for 4, 6 and 8 rows, the W6 ABI 5 library and both peer protocol v3 libraries
with their matching Python code. The W5 and W6 samplers also require both files in the
[sampling overlay](../docker/overlay-sampling/README.md). See the [source map](../kernels/README.md)
and [build notes](../kernels/BUILD-NOTES.md).

The compiler can embed temporary paths, so rebuilt binaries can have different hashes.
Use the [regression checks](../verify/README.md) and run `./ds41 verify --full` after starting
both containers from the rebuilt checkout. See [NOTICE](../NOTICE) for third-party provenance.
