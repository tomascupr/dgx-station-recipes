"""Verify the two extra MXFP8 buckets on a GB300 in the pinned image without loading weights."""
import hashlib
import json
import sys
from pathlib import Path

import torch
from flashinfer.gemm.gemm_base import AutoTuner, _cute_dsl_gemm_mxfp8_runner, _MM_MXFP8_CUTE_DSL_TUNING_CONFIG
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize


def quantize(m, k):
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    return mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)


def check(path):
    raw = path.read_bytes()
    assert path.stem.endswith(hashlib.sha256(raw).hexdigest()[:8])
    data = json.loads(raw)
    digest = data.pop("_generation")
    # allow-sha256: check the generated FlashInfer configuration's content address in this offline test.
    assert digest == hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    tuner = AutoTuner.get()
    assert tuner.load_configs(str(path))
    runner = _cute_dsl_gemm_mxfp8_runner(*torch.cuda.get_device_capability(), True, torch.bfloat16)
    workspace = torch.empty(41943040, device="cuda", dtype=torch.uint8)
    checks = 0
    for seed in (1214, 3919, 4927):
        torch.manual_seed(seed)
        for k, n, rows, expected in (
            (1280, 4096, (257, 327, 384, 511, 512), [[128, 128], [1, 1], False, False, 1]),
            (5120, 1536, (3073, 3200, 3310, 3456, 3584), [[256, 192], [2, 2], False, False, 1]),
        ):
            b, bs = quantize(n, k)
            for m in rows:
                a, scales = quantize(m, k)
                out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
                args = [a, b.t(), scales, bs, torch.bfloat16, out, workspace]
                chosen, tactic = tuner.choose_one(custom_op="mxfp8_gemm", runners=[runner],
                    tuning_config=_MM_MXFP8_CUTE_DSL_TUNING_CONFIG, inputs=args)
                assert json.loads(json.dumps(tactic)) == expected, (m, k, n, tactic)
                runner(inputs=args, tactic=-1)
                baseline = out.clone()
                out.fill_(float("nan"))
                chosen(inputs=args, tactic=tactic)
                assert torch.isfinite(out).all() and torch.equal(out, baseline), (m, k, n, seed)
                checks += 1
    print(f"PASS {checks} exact matches against the prior fallback across both buckets")


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.005)
    check(Path(sys.argv[1]))
