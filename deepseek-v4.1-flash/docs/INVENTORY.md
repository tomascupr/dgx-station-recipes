# Release inventory

Run these commands from `deepseek-v4.1-flash/` in a Git checkout. The first lists the tracked recipe
files in the index. The second lists the files in the current commit.

```bash
git ls-files -- .
git ls-tree -r --name-only HEAD -- .
```

| Location | Role |
|---|---|
| `ds41`, `scripts/`, `serve/` | Install, launch, inspect and stop the two containers |
| [config/recipe.env](../config/recipe.env) | Select the fast paths, default rowmap and FlashInfer tuning file under `fastpath/hook/` |
| [docker/](../docker/README.md) | Mount the frontend, decoder and sampling overlays in vLLM and b12x in the RTX sidecar |
| [fastpath/](../fastpath/README.md) | Load Python hooks, native libraries and the MegaMoE headers |
| [kernels/](../kernels/README.md) | Map each prebuilt library to its sources and rebuild script |
| [verify/](../verify/README.md), `tools/` | Run regression checks and benchmarks, inspect traces and check release files |

The peer kernels have one source tree at [fastpath/peer3/csrc/](../fastpath/peer3/csrc/).
`kernels/peer3/build.sh` builds both device libraries from that tree. The tracked `.so` files
under `fastpath/` let the launcher use the matching binaries without a separate build.

See [NOTICE](../NOTICE) for upstream sources, third-party notices and benchmark data provenance.
