# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM PR #61161 for the 0.31.0 block verifier and local fused draft kernels.
"""GPU regression for vLLM #61161 and the local DSpark drafts. No model required.

Run python3 -I verify/step_seed.py in the patched image on one GB300, with libw6mk.so
beside fastpath/w6_markov.py. Use --vllm-only to reproduce the bias on stock 0.31.0.
"""
import argparse
import sys
from pathlib import Path

import torch
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample


def check_rounds(probabilistic):
    """Adapted from vLLM #61161 test_multiround_rejection_sample_is_unbiased."""
    trials, length, k = 32768, 6, 2
    p0 = 0.3 if probabilistic else 0.5
    target = torch.tensor([p0, 1 - p0], device="cuda")
    draft = torch.tensor([0.7, 0.3], device="cuda").log()
    cache = torch.empty(trials, k, 2, device="cuda") if probabilistic else None
    seeds = torch.arange(trials, device="cuda")
    temp = torch.ones(trials, device="cuda")
    output = torch.full((trials, length + k), -1, device="cuda")
    output[:, 0] = torch.multinomial(target, trials, replacement=True)
    lengths = torch.ones_like(seeds)
    offsets = torch.arange(k + 1, device="cuda")
    accepted = 0
    for _ in range(length - 1):
        active = (lengths < length).nonzero().flatten()
        n = active.numel()
        if not n:
            break
        starts = lengths[active]
        proposals = torch.zeros(n, k + 1, dtype=torch.int64, device="cuda")
        proposals[:, 0] = output[active, starts - 1]
        if probabilistic:
            for step in range(k):
                proposals[:, step + 1] = gumbel_sample(
                    draft.expand(n, -1), active, temp, seeds, starts + step,
                    apply_temperature=True, is_drafting=True, logits_cache=cache,
                    logits_cache_col=torch.tensor(step, device="cuda"),
                )
        sampled, counts = rejection_sample(
            target_logits=target.log().expand(n * (k + 1), -1).contiguous(),
            draft_logits=cache, draft_sampled=proposals.flatten(),
            cu_num_logits=torch.arange(n + 1, dtype=torch.int32, device="cuda") * (k + 1),
            pos=(starts[:, None] + offsets).flatten(), idx_mapping=active,
            expanded_idx_mapping=active.repeat_interleave(k + 1),
            expanded_local_pos=offsets.repeat(n), temperature=temp, seed=seeds,
            num_speculative_steps=k, use_block_verification=True,
        )
        for column in range(k + 1):
            valid = counts > column
            output[active[valid], starts[valid] + column] = sampled[valid, column]
        lengths[active] += counts
        accepted += (counts - 1).sum().item()
    committed = output[:, 1:length]
    assert accepted > trials and ((committed == 0) | (committed == 1)).all()
    observed = (committed == 0).float().mean(0)
    error = (observed - p0).abs().max().item()
    print(f"{probabilistic=} target={p0} observed={[round(x, 4) for x in observed.tolist()]} max_error={error:.4f}")
    return error


def check_fused():
    """Zero biases isolate each sampler. Use uncached vLLM and explicit step keys as the oracle."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fastpath"))
    from w5_markov import FusedMarkovSampler
    from w6_markov import FusedMarkovLoop

    vocab = 129280
    weight = torch.zeros(vocab, 256, device="cuda", dtype=torch.bfloat16)
    for batch, k in ((1, 7), (2, 5), (9, 3)):
        base = torch.randn(batch, k, vocab, device="cuda", dtype=torch.bfloat16)
        temp = torch.ones(batch, device="cuda")
        if batch > 1:
            temp[-1] = 0.0
        seeds = 0x1FEDCBA987654321 + torch.arange(batch, device="cuda")
        mapping = torch.arange(batch, device="cuda", dtype=torch.int32).flip(0)
        expanded = mapping.repeat_interleave(k)
        pos = (194000 + torch.arange(k, device="cuda")).repeat(batch)
        cache = torch.empty_like(base)
        tokens = torch.full((batch, k), -1, device="cuda")
        if batch == 1:
            loop = FusedMarkovLoop(weight, weight, batch, k)
            ids = torch.zeros(1, device="cuda", dtype=torch.int32)
            loop.run(base, ids, ids.long(), expanded, pos, temp, seeds, cache, tokens)
        else:
            sampler = FusedMarkovSampler(batch, vocab, weight, False)
            bias = torch.zeros_like(base[:, 0])
            for step in range(k):
                sampler.sample_step(base, bias, step, expanded, pos, temp, seeds, cache, tokens)
        assert torch.equal(cache[mapping.long()], base), f"cache mismatch at {batch=}"
        for step in range(k):
            args = base[:, step], mapping, temp
            draw_pos = pos.view(batch, k)[:, step] - 1
            expected = gumbel_sample(*args, seeds ^ (step << 32), draw_pos, True, True)
            cached = gumbel_sample(*args, seeds, draw_pos, True, True, cache, torch.tensor(step, device="cuda"))
            assert torch.equal(cached, expected), f"vLLM mismatch at {batch=} {step=}"
            assert torch.equal(tokens[:, step], expected), f"fused mismatch at {batch=} {step=}"
        print(f"{batch=} {k=} cache and draft tokens match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-only", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    errors = [check_rounds(p) for p in (False, True)]
    if not args.vllm_only:
        check_fused()
    # 1.5 percentage points is over 5 standard errors at p=0.5.
    if max(errors) > 0.015:
        raise SystemExit("FAIL: block verification biased a token marginal")
    print("PASS")
