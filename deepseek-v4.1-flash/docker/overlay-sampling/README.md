# Step-aware sampling for the pinned vLLM 0.31.0 image

The two mounted Python files start with the copies in the Studio image,
`sha256:c1c9f6fd5c109ba7f0546a59f5b2f15fb87f64c77782e90a27b648b42a8e67c3`. They carry the production code from
[vLLM 61161](https://github.com/vllm-project/vllm/pull/61161) and the adaptive
verification guard from [vLLM 60945](https://github.com/vllm-project/vllm/pull/60945).
The files retain their upstream license headers. The patch in this directory
is the complete diff against the image. Apply it at the Python package root
with `patch -p1 -F0` to reproduce the overlays from clean copies.

For a CPU check, run `python3 -IB verify/step_seed_cpu.py /path/to/stock/vllm`
from the recipe root with a clean copy of the image's Python package and
`patch` available. It reproduces both overlays in a temporary directory
and verifies the two-step sampling probabilities exactly.

The draft path must also use the per-step seed. Keep the two overlays, W5
Triton code, W6 host code and the rebuilt W6 ABI 5 library together. To check
the statistical regression and compare fused draft tokens with the vLLM
reference, run `python3 -I verify/step_seed.py` on a GB300 in the same image
with both overlays mounted and the matching recipe visible. No checkpoint is
needed. Use `--vllm-only` on an unmodified image for the negative control.
