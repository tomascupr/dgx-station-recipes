"""Pinned shared-memory channel between GB300 vLLM and the RTX PRO 6000 sidecar.

DGX Station CUDA exposes either the GB300 or the RTX PRO 6000 per process, never both.
Both containers map one /dev/shm file and register it with cudaHostRegister(portable|mapped).
Because the RTX sidecar holds each split layer's permuted gate weights (140 MiB total),
the GB300 sends only the layer input rows x (and optional padding mask) at the very start
of Inkling2MoE.forward, so the RTX runs routing + SM120/Humming experts + combine fully
overlapped with the GB300's hot (TRT-LLM-gen) and Grace spill (NVLink-C2C) tiers.

Layout (4096-byte aligned sections):
  hdr int64[64]: [0] req seq, [1] layer, [2] tokens M, [3] has_pad (0/1),
                 [16] resp seq, [32] sidecar ready, [48] error seq
  pad uint8[MAXM]           optional padding mask (GB300 -> RTX)
  x   bf16[MAXM, 4608]      layer input rows      (GB300 -> RTX)
  y   bf16[MAXM, 4608]      cold experts partial  (RTX -> GB300)

The GB300 side is three Triton launches with zero host synchronization, so every MoE layer
records cleanly into vLLM CUDA graphs.
"""
from __future__ import annotations

import mmap
import os

import torch
import triton
import triton.language as tl

H = 4608
MAXM = 8192
HDR = 64 * 8
OFF_PAD = 4096
OFF_X = OFF_PAD + MAXM  # 12288, 4096-byte aligned
OFF_Y = OFF_X + MAXM * H * 2  # 75509760, 4096-byte aligned
SIZE = OFF_Y + MAXM * H * 2

REQ, LAYER, M_, PAD_FLAG, RESP, READY, ERR = 0, 1, 2, 3, 16, 32, 48
READY_MAGIC = 0x5EED
MAX_SPINS = 1 << 27


def _cpu_views(buf: mmap.mmap) -> dict[str, torch.Tensor]:
    def view(off: int, n: int, dtype: torch.dtype) -> torch.Tensor:
        return torch.frombuffer(buf, dtype=dtype, count=n, offset=off)

    return {
        "hdr": view(0, 64, torch.int64),
        "pad": view(OFF_PAD, MAXM, torch.uint8),
        "x": view(OFF_X, MAXM * H, torch.bfloat16).view(MAXM, H),
        "y": view(OFF_Y, MAXM * H, torch.bfloat16).view(MAXM, H),
    }


def open_channel(path: str, create: bool) -> dict:
    """Map the channel file, pin it for this process's GPU, and return CPU tensor views."""
    fd = os.open(path, os.O_RDWR | (os.O_CREAT if create else 0), 0o600)
    try:
        if create:
            os.ftruncate(fd, SIZE)
        elif os.fstat(fd).st_size != SIZE:
            raise RuntimeError(
                f"INKLING2_PEER: {path} has size {os.fstat(fd).st_size}, expected {SIZE}"
            )
        buf = mmap.mmap(fd, SIZE)
    finally:
        os.close(fd)
    cpu = _cpu_views(buf)
    rc = torch.cuda.cudart().cudaHostRegister(cpu["hdr"].data_ptr(), SIZE, 0x3)  # portable | mapped
    if int(rc) != 0:
        buf.close()
        raise RuntimeError(f"INKLING2_PEER: cudaHostRegister({path}) failed ({rc})")
    cpu["_mmap"] = buf
    return cpu


@triton.jit
def _send_kernel(
    x_ptr,
    pad_ptr,
    sx_ptr,
    spad_ptr,
    fence_ptr,
    HAS_PAD: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    for h0 in tl.range(0, H, BLOCK):
        tl.store(sx_ptr + row * H + h0 + offs, tl.load(x_ptr + row * H + h0 + offs))
    if HAS_PAD:
        tl.store(spad_ptr + row, tl.load(pad_ptr + row))
    tl.atomic_add(fence_ptr, 0, sem="release", scope="sys")


@triton.jit
def _publish_kernel(
    hdr_ptr,
    seq_ptr,
    layer,
    m,
    has_pad,
    REQ_OFF: tl.constexpr,
    LAYER_OFF: tl.constexpr,
    M_OFF: tl.constexpr,
    PAD_OFF: tl.constexpr,
):
    s = tl.load(seq_ptr) + 1
    tl.store(seq_ptr, s)
    tl.store(hdr_ptr + LAYER_OFF, layer)
    tl.store(hdr_ptr + M_OFF, m)
    tl.store(hdr_ptr + PAD_OFF, has_pad)
    tl.atomic_xchg(hdr_ptr + REQ_OFF, s, sem="release", scope="sys")


@triton.jit
def _wait_kernel(
    hdr_ptr,
    seq_ptr,
    max_spins,
    RESP_OFF: tl.constexpr,
    ERR_OFF: tl.constexpr,
):
    s = tl.load(seq_ptr)
    v = tl.atomic_add(hdr_ptr + RESP_OFF, 0, sem="acquire", scope="sys")
    n = 0
    while (v != s) & (n < max_spins):
        v = tl.atomic_add(hdr_ptr + RESP_OFF, 0, sem="acquire", scope="sys")
        n += 1
    if v != s:
        tl.store(hdr_ptr + ERR_OFF, s)


class GB300Side:
    """GB300 vLLM side: device UVA views of /dev/shm channel and 3 CUDA-graph-safe launches."""

    def __init__(self, path: str, device: torch.device):
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor as uva

        self.cpu = open_channel(path, create=False)
        self.dev = {k: uva(v) for k, v in self.cpu.items() if not k.startswith("_")}
        self.seq = torch.zeros(1, dtype=torch.int64, device=device)
        self.fence = torch.zeros(1, dtype=torch.int32, device=device)
        self._dummy_pad = torch.zeros(1, dtype=torch.uint8, device=device)
        import time
        self.cpu["hdr"][ERR] = 0
        self.cpu["hdr"][RESP] = -1
        self.cpu["hdr"][REQ] = 0
        deadline = time.monotonic() + 5.0
        while int(self.cpu["hdr"][RESP]) != 0:
            if time.monotonic() > deadline:
                raise RuntimeError("INKLING2_PEER: sidecar did not acknowledge channel reset")
            time.sleep(0.001)

    def send(self, x: torch.Tensor, layer: int, is_padding: torch.Tensor | None = None) -> None:
        m = x.shape[0]
        if m > MAXM:
            raise RuntimeError(f"INKLING2_PEER: {m} tokens exceed channel MAXM={MAXM}")
        d = self.dev
        has_pad = is_padding is not None
        pad_ptr = is_padding.view(torch.uint8) if has_pad else self._dummy_pad
        # H = 4608 = 9 * 512: exact multiple of BLOCK=512 with zero tail mask.
        _send_kernel[(m,)](
            x, pad_ptr, d["x"], d["pad"], self.fence, HAS_PAD=has_pad, H=H, BLOCK=512
        )
        _publish_kernel[(1,)](
            d["hdr"],
            self.seq,
            layer,
            m,
            1 if has_pad else 0,
            REQ_OFF=REQ,
            LAYER_OFF=LAYER,
            M_OFF=M_,
            PAD_OFF=PAD_FLAG,
        )

    def wait_add(self, out: torch.Tensor) -> None:
        _wait_kernel[(1,)](self.dev["hdr"], self.seq, MAX_SPINS, RESP_OFF=RESP, ERR_OFF=ERR)
        out.add_(self.dev["y"][: out.shape[0]])
