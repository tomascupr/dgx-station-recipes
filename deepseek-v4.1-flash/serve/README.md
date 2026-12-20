# serve

The engine behind the `ds41` CLI.  It starts the RTX sidecar, then the GB300 vLLM server, and verifies
readiness.  The user-facing commands are `ds41 up`, `ds41 down`, `ds41 status`, `ds41 logs`,
`ds41 verify`; `serve.sh` is the same lifecycle without the friendly wrapper.

```bash
./serve.sh start      # RTX sidecar (required) + vLLM
./serve.sh status     # health, endpoint, sample curl, GPU memory, uptime
./serve.sh doctor     # preflight in plain English
./serve.sh logs       # follow the vLLM log
./serve.sh logs sidecar
./serve.sh stop       # stop ds41 + sidecar; return state ownership (never touches anything else)
./serve.sh down       # stop + remove both containers; return state ownership
```

## Configuration

`./ds41 install` creates `~/.ds41/config.env` on first install and preserves it on upgrades.
The [example](../config/ds41.env.example) uses environment variables as overrides.
[recipe.env](../config/recipe.env) fixes the fastpath list, MegaMoE rowmap and FlashInfer tuning file.

The installer downloads the official 1017 checkpoint by default. The separate
[cached coding comparison](../docs/CACHED-TOOLS.md) used 1214. New configs set
`DS41_OFFLOAD_GB=0`. Earlier configs can retain 120 GB of host KV overflow.
Both use host memory for Engram.

If you moved the checkout, update the absolute paths for the fastpath, hook, sitecustomize, b12x
and overlays in your existing config. `DS41_FASTPATH_DIR` must point to this checkout's `fastpath/`.
For an upgrade, stop both containers with `./ds41 down` from the recipe root before changing the
mounted files. Start them with `./ds41 up` and run `./ds41 verify`.

- **GPUs** are auto-detected by name: the first `NVIDIA GB300` and the first `RTX PRO 6000`.  Set
  `DS41_GPU_GB300` / `DS41_GPU_RTX` to a UUID to pin one.  The RTX A2000 (if present) is ignored.
- **Utilisation** defaults to `DS41_UTIL_DEFAULT` in `../config/recipe.env` (a GB300 that runs only ds41).  Lower
  `DS41_UTIL` if another process shares the GB300, and set `DS41_GPU_RESERVE_MIB` to what that process may still
  allocate after ds41 is up: the startup memory guard keeps that much free after capture.
- **API key**: generated once at `~/.ds41/api-key` (mode 600) if missing; the CLI prints it once.
  The server receives it through a private `--env-file`, never on the command line.
- **Both GPUs are required.**  The GB300 loads 198.6 GiB and has 252 GiB; the ~87 GiB of cold experts live on
  the RTX PRO 6000.  If it is missing, `serve.sh` refuses to start: `found only the GB300 / Fix: install the
  RTX PRO 6000 (96 GB); the model does not fit in the GB300 alone.`
- **Port** defaults to `30003`. vLLM binds to `0.0.0.0` on the host network and serves the
  OpenAI-compatible API at `/v1`. Limit network access to intended clients.

## What it runs

- The RTX sidecar runs `peer_server3.py` with `--ipc host --network none`, `PEER3_PREFETCH_K=4`
  and a 30-second in-call wait bound. Peer tier v3 handles up to 128 tokens per MoE call.
  Larger calls use the v2 b12x path on the same sidecar.
- Both containers execute `/usr/bin/numactl` from the image.  The compatibility/preflight check requires it;
  there is no no-numactl fallback, and the host binary is never mounted.
- The GB300 runs vLLM with `deep_gemm_mega_moe`, `nvfp4_ds_mla` KV and a 524,288-token context.
  Single-request DSpark normally verifies 3, 5 or 7 drafts. The shared-batch caps are 5 for 2–8
  requests and 3 for 9–32. See [the architecture notes](../docs/ARCHITECTURE.md) for the copy path
  and the sampling correction.

Both containers use `vllm/vllm-openai:v0.31.0`. The [mount table](../docker/README.md) lists the
read-only code and assets, including `overlay-1017`, `overlay-58132` and `overlay-sampling`.

Startup checks the GPUs, checkpoint files, image tag, vendored DeepGEMM hashes, overlay targets,
runtime assets and `numactl`. A missing key is generated locally. The [boot gate](../verify/preflight.sh)
in `ds41 verify` checks the active components, MegaMoE JIT, peer3 finish fold, FlashInfer config load,
memory guard and known fallback messages.
