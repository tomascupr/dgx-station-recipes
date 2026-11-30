"""Direct NVLink-C2C pinned-Grace NVFP4 MoE tier for Inkling 2 Small on GB300.

Coldest NVFP4 experts are repacked with vLLM HummingNVFP4Experts at load time, then their
packed weights and block scales are moved into anonymous host memory pinned with
cudaHostRegister(portable|mapped). The GB300 reads them directly in place over NVLink-C2C
at ~300-350 GB/s without TMA faults, staging copies, or host synchronization, recording
cleanly into vLLM V2 CUDA graphs.
"""
from __future__ import annotations

import functools
import math
import mmap

import torch
import triton
import triton.language as tl

from vllm.models.inkling2.nvidia.ops.activation import swiglu_quantize
from vllm.models.inkling2.nvidia.ops.moe import NUM_COUNTERS, combine, route
from vllm.models.inkling2.nvidia.ops.moe_humming import HummingNVFP4Experts
from vllm.models.inkling2.nvidia.ops.trtllm_bmm import ExpertPlan, _TILES


def alloc_pinned_grace(shape: tuple[int, ...], dtype: torch.dtype):
    """Allocate anonymous page-aligned Grace memory and register it for UVA GPU reads.

    Returns (mmap_buf, cpu_tensor, gpu_uva_tensor). Caller must retain mmap_buf and cpu_tensor.
    """
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor as uva

    count = math.prod(shape)
    nbytes = count * dtype.itemsize
    alloc_bytes = max(((nbytes + 4095) // 4096) * 4096, 4096)
    buf = mmap.mmap(-1, alloc_bytes)
    cpu = torch.frombuffer(buf, dtype=dtype, count=count).view(*shape)
    rc = torch.cuda.cudart().cudaHostRegister(cpu.data_ptr(), alloc_bytes, 0x3)  # portable | mapped
    if int(rc) != 0:
        buf.close()
        raise RuntimeError(
            f"INKLING2_GRACE: cudaHostRegister({alloc_bytes / (1 << 30):.3f} GiB) failed ({rc})"
        )
    return buf, cpu, uva(cpu)


@functools.cache
def grace_plan(tokens: int, topk: int, num_experts: int) -> ExpertPlan:
    tile = next(t for max_tokens, t in _TILES if tokens <= max_tokens)
    rows = tokens * topk
    max_ctas = min(num_experts, rows) + (rows - min(num_experts, rows)) // tile
    return ExpertPlan(tile, max_ctas, (0, 0))


@triton.jit
def _combine_add_kernel(
    Down,
    Src2Dst,
    Out,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    any_hit = tl.zeros((), tl.int32)
    for slot in tl.static_range(TOPK):
        row = tl.load(Src2Dst + token * TOPK + slot).to(tl.int64)
        hit = row >= 0
        any_hit = any_hit | hit.to(tl.int32)
        acc += tl.load(Down + row * H + cols, hit, other=0.0).to(tl.float32)
    if any_hit != 0:
        cur = tl.load(Out + token * H + cols).to(tl.float32)
        tl.store(Out + token * H + cols, (cur + acc).to(tl.bfloat16))


def combine_add(down: torch.Tensor, src2dst: torch.Tensor, topk: int, out: torch.Tensor) -> torch.Tensor:
    tokens = src2dst.numel() // topk
    hidden = down.shape[1]
    block = 256  # 4608 = 18 * 256
    _combine_add_kernel[(tokens, hidden // block)](
        down, src2dst, out, H=hidden, TOPK=topk, BLOCK=block, num_warps=4
    )


class GraceNVFP4Tier:
    """Holds one layer's Grace-resident NVFP4 spill experts via HummingNVFP4Experts over UVA."""

    def __init__(
        self,
        num_experts: int,
        start_id: int,
        hidden: int,
        inter: int,
        topk: int,
        gate_cap: float,
        up_cap: float,
        device: torch.device,
    ):
        self.num_experts = num_experts
        self.hidden = hidden
        self.inter = inter
        self.shapes = ((2 * inter, hidden), (hidden, inter))
        self.topk = topk
        self.gate_cap = gate_cap
        self.up_cap = up_cap
        self.device = device
        self._keep: list = []
        self._staging: dict[str, torch.Tensor] = {}
        self.humming: HummingNVFP4Experts | None = None

        self.w13_amax = torch.empty((num_experts,), dtype=torch.float32, device=device)
        self.w2_amax = torch.empty((num_experts,), dtype=torch.float32, device=device)
        self.ones = torch.ones((num_experts,), dtype=torch.float32, device=device)
        self.bounds = torch.tensor([start_id, start_id + num_experts], dtype=torch.int32, device=device)
        self.counts = torch.zeros(num_experts, dtype=torch.int32, device=device)
        self.counters = torch.zeros(NUM_COUNTERS, dtype=torch.int32, device=device)

    def stage_tensor(self, name: str, cpu_slice: torch.Tensor) -> None:
        """Accept one checkpoint tensor slice on CPU; finalize into pinned Grace Humming layout once all 4 arrive."""
        if name == "w13_weight_amax":
            self.w13_amax.copy_(cpu_slice)
            return
        if name == "w2_weight_amax":
            self.w2_amax.copy_(cpu_slice)
            return
        self._staging[name] = cpu_slice.contiguous()
        needed = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
        if all(k in self._staging for k in needed):
            self._finalize()

    def _finalize(self) -> None:
        dev = self.device
        st = self._staging
        w13 = st.pop("w13_weight").to(dev)
        s13 = st.pop("w13_weight_scale").to(dev)
        w2 = st.pop("w2_weight").to(dev)
        s2 = st.pop("w2_weight_scale").to(dev)
        hum = HummingNVFP4Experts({"w13": (w13, s13, self.ones), "w2": (w2, s2, self.ones)}, self.shapes)
        del w13, s13, w2, s2
        for proj in ("w13", "w2"):
            for k in ("weight", "weight_scale"):
                t = hum.tensors[proj].get(k)
                if isinstance(t, torch.Tensor):
                    buf, cpu, uva = alloc_pinned_grace(tuple(t.shape), t.dtype)
                    cpu.copy_(t.cpu())
                    self._keep.append((buf, cpu))
                    hum.tensors[proj][k] = uva
        self.humming = hum
        torch.cuda.empty_cache()

    def forward_add(
        self,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        gate_bias: torch.Tensor,
        route_scale: float,
        denom13: torch.Tensor,
        denom2: torch.Tensor,
        out: torch.Tensor | None,
        is_padding: torch.Tensor | None = None,
    ) -> None:
        assert self.humming is not None, "GraceNVFP4Tier not finalized"
        plan = grace_plan(x.shape[0], self.topk, self.num_experts)
        routing, quantized = route(
            x,
            gate_weight,
            gate_bias,
            self.counters,
            self.counts,
            self.topk,
            route_scale,
            self.bounds,
            plan,
            self.w13_amax,
            denom13,
            is_padding,
        )
        src2dst, gammas, rows, tiles = routing
        gate_up = self.humming.bmm(quantized, "w13", tiles, plan)
        m = plan.max_ctas
        activated = swiglu_quantize(
            gate_up,
            gammas,
            self.gate_cap,
            self.up_cap,
            (rows, tiles[2 * m + 2 :], tiles[:m]),
            plan.tile,
            self.w2_amax,
            denom2,
        )
        del gate_up
        down = self.humming.bmm(activated, "w2", tiles, plan)
        if out is None:
            return combine(down, src2dst, self.topk, x.dtype)
        combine_add(down, src2dst, self.topk, out)
        return out
