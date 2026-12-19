"""Apply the backport to a temporary stock vLLM copy and check the two-step bias exactly.

Usage: python3 -I verify/step_seed_cpu.py /path/to/stock/vllm
Only the two patched .py files are needed. No torch, Triton or GPU required.
"""
import ast
from fractions import Fraction
from itertools import product
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

GPU = Path("v1/worker/gpu")
GUMBEL = GPU / "sample/gumbel.py"
REJECTION = GPU / "spec_decode/rejection_sampler_utils.py"
OVERLAY = Path(__file__).resolve().parents[1] / "docker/overlay-sampling"
PATCH = OVERLAY / "vllm-0.31.0.diff"


def acceptance_key(package):
    """Run just the scalar seed calculation that feeds tl_rand32 in _rejection_kernel."""
    gumbel = ast.parse((package / GUMBEL).read_text())
    rejection = ast.parse((package / REJECTION).read_text())
    kernel = next(n for n in rejection.body if getattr(n, "name", "") == "_rejection_kernel")
    assignments = {ast.unparse(n.targets[0]): n for n in ast.walk(kernel) if isinstance(n, ast.Assign)}
    draw = assignments["u"].value
    assert ast.unparse(draw.func) == "tl_rand32"
    module = ast.parse("def key(seed, i, USE_BLOCK_VERIFICATION): pass")
    fn = module.body[0]
    fn.body = [ast.Return(value=draw.args[0])]
    if "step_seed" in assignments:
        helper = next(n for n in gumbel.body if getattr(n, "name", "") == "spec_step_seed")
        helper.decorator_list.clear()
        module.body.insert(0, helper)
        fn.body.insert(0, assignments["step_seed"])
    env = {"tl": SimpleNamespace(cast=lambda x, dtype: dtype(x), int64=int)}
    exec(compile(ast.fix_missing_locations(module), "<acceptance>", "exec"), env)
    return env["key"]


def second_token_zero(key):
    # Two proposals always predict zero. For p=(.5,.5), the two block acceptance
    # thresholds are .25/(.25 + 1 - .5)=1/3 and 1/4. Rejection emits a one.
    # If both tests fail, the next round starts at the old step 1 position.
    # Each independent uniform needs only 12 cells to represent both thresholds.
    keys = [(key(42, step, True), pos) for pos, step in [(0, 0), (1, 1), (1, 0), (2, 1)]]
    draws = list(dict.fromkeys(keys))
    count = 0
    for cells in product(range(12), repeat=len(draws)):
        values = dict(zip(draws, cells))
        u0, u1, v0, v1 = (values[k] for k in keys)
        count += u1 < 3 or (u0 >= 4 and (v0 < 4 or v1 < 3))
    return Fraction(count, 12 ** len(draws))


def check(stock):
    with tempfile.TemporaryDirectory() as tmp:
        package = Path(tmp) / "vllm"
        for path in (GUMBEL, REJECTION):
            (package / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(stock / path, package / path)
        before = second_token_zero(acceptance_key(package))
        subprocess.run(["patch", "-p1", "-F", "0", "-i", PATCH], cwd=tmp, check=True, stdin=subprocess.DEVNULL)
        for path in (GUMBEL, REJECTION):
            assert (package / path).read_bytes() == (OVERLAY / "vllm" / path).read_bytes(), path
        key = acceptance_key(package)
        after = second_token_zero(key)
        assert (before, after) == (Fraction(5, 12), Fraction(1, 2)), (before, after)
        for seed in (0, 1, -1, -(2**63), 2**63 - 1):
            for step in range(32):
                assert key(seed, step, True) == seed ^ (step << 32)
                assert key(seed, step, False) == seed
        print(f"PASS: exact second-token P(0) for a fair target, stock {before}, patched {after}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 -IB verify/step_seed_cpu.py /path/to/stock/vllm")
    check(Path(sys.argv[1]))
