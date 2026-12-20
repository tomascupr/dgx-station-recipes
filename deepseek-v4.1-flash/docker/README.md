# Container mounts

`./ds41 install` pulls the official `vllm/vllm-openai:v0.31.0` image. The
[launcher](../serve/serve.sh) mounts these files read-only from the recipe checkout.

| Source relative to this directory | Container destination |
|---|---|
| [overlay-1017/vllm/](overlay-1017/README.md) | Corresponding frontend files in the GB300 image's `vllm` package |
| [overlay-58132/vllm/](overlay-58132/README.md) | Corresponding decoder and cache files in `vllm` |
| [overlay-sampling/vllm/](overlay-sampling/README.md) | `vllm/v1/worker/gpu/sample/gumbel.py` and `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` |
| `../fastpath/sitecustomize.py` | `/usr/lib/python3.12/sitecustomize.py` on the GB300 |
| `../fastpath/` | `/fastpath` on the GB300 |
| `../fastpath/hook/` | `/w` on the GB300 and `/opt/ds41/hook` on the RTX |
| `../fastpath/peer3/` | `/opt/ds41/peer3` on the RTX |
| `b12x/` | `/opt/ds41/b12x` on the RTX |

The launcher mounts individual Python files under `vllm`. The diff files document how to
reproduce the overlays. Keep the two sampler files, W5 code and W6 ABI 5 library together
when changing versions. Restart both containers from the same checkout.

See [third-party credits](../fastpath/THIRD_PARTY.md) and [NOTICE](../NOTICE) for the
upstream revisions and licences, including the checkpoint encoder and vendored b12x files.
