#!/usr/bin/env python3
"""RTX PRO 6000 sidecar for Inkling 2 Small cold experts.

Runs inside the vllm/vllm-openai:inkling-2-mini container pinned to the RTX PRO 6000 (SM 12.0).
Loads each split layer's cold experts and permuted router gate from the checkpoint, creates the
pinned /dev/shm channel, captures per-(layer, M, has_pad) CUDA graphs for decode token counts,
and serves requests using vLLM's native SM120 Triton or Humming NVFP4 kernels.

    sidecar.py MODEL_DIR PLACEMENT_JSON CHANNEL_PATH [--backend triton|humming]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import signal
import sys
import time

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from channel import (  # noqa: E402
    ERR,
    H,
    LAYER,
    M_,
    MAXM,
    PAD_FLAG,
    READY,
    READY_MAGIC,
    REQ,
    RESP,
    open_channel,
)

from vllm.models.inkling2.nvidia.ops.activation import swiglu_quantize
from vllm.models.inkling2.nvidia.ops.moe import NUM_COUNTERS, combine, route
from vllm.models.inkling2.nvidia.ops.moe_humming import HummingNVFP4Experts
from vllm.models.inkling2.nvidia.ops.moe_sm120 import bmm as bmm_sm120
from vllm.models.inkling2.nvidia.ops.trtllm_bmm import ExpertPlan, _TILES

INTER = 2304
TOPK = 8
GATE_CAP = 4.0
UP_CAP = 25.0
ROUTE_SCALE = 8.0
SHAPES = ((2 * INTER, H), (H, INTER))
GRAPH_M = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 24, 28, 32,
    36, 40, 48, 56, 64, 72, 80, 96, 112, 128, 144, 160, 192, 256, 384, 512,
)


def sm120_plan(tokens: int, num_experts: int) -> ExpertPlan:
    tile = next(t for max_tokens, t in _TILES if tokens <= max_tokens)
    rows = tokens * TOPK
    max_ctas = min(num_experts, rows) + (rows - min(num_experts, rows)) // tile
    return ExpertPlan(tile, max_ctas, (0, 0))


class ColdLayer:
    def __init__(
        self,
        layer: int,
        nvfp4: bool,
        start_cold: int,
        n_cold: int,
        gate_weight: torch.Tensor,
        gate_bias: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_amax: torch.Tensor | None,
        w13_denom: torch.Tensor | None,
        w2_amax: torch.Tensor | None,
        w2_denom: torch.Tensor | None,
        backend: str,
        device: torch.device,
    ):
        self.layer = layer
        self.nvfp4 = nvfp4
        self.n_cold = n_cold
        self.gate_weight = gate_weight
        self.gate_bias = gate_bias
        self.w13_weight = w13_weight
        self.w13_scale = w13_scale
        self.w2_weight = w2_weight
        self.w2_scale = w2_scale
        self.w13_amax = w13_amax
        self.w13_denom = w13_denom
        self.w2_amax = w2_amax
        self.w2_denom = w2_denom
        self.bounds = torch.tensor([start_cold, start_cold + n_cold], dtype=torch.int32, device=device)
        self.counts = torch.zeros(n_cold, dtype=torch.int32, device=device)
        self.counters = torch.zeros(NUM_COUNTERS, dtype=torch.int32, device=device)
        self.ones = torch.ones(n_cold, dtype=torch.float32, device=device)
        self.humming: HummingNVFP4Experts | None = None
        if backend == "humming" and nvfp4:
            weights = {
                "w13": (self.w13_weight, self.w13_scale, self.ones),
                "w2": (self.w2_weight, self.w2_scale, self.ones),
            }
            self.humming = HummingNVFP4Experts(weights, SHAPES)
            # Release raw checkpoint layout once Humming has repacked into its own tensors.
            self.w13_weight = torch.empty(0, dtype=torch.uint8, device=device)
            self.w13_scale = torch.empty(0, dtype=torch.float8_e4m3fn, device=device)
            self.w2_weight = torch.empty(0, dtype=torch.uint8, device=device)
            self.w2_scale = torch.empty(0, dtype=torch.float8_e4m3fn, device=device)

    def _gemm(self, quantized, name: str, tiles: torch.Tensor, plan: ExpertPlan, proj: int) -> torch.Tensor:
        if self.humming is not None:
            return self.humming.bmm(quantized, name, tiles, plan)
        act, act_scale, row_scale = quantized
        w = self.w13_weight if proj == 0 else self.w2_weight
        ws = self.w13_scale if proj == 0 else self.w2_scale
        return bmm_sm120(act, act_scale, row_scale, w, ws, self.ones, tiles, plan, proj)

    def forward(self, x: torch.Tensor, is_padding: torch.Tensor | None) -> torch.Tensor:
        plan = sm120_plan(x.shape[0], self.n_cold)
        routing, quantized = route(
            x,
            self.gate_weight,
            self.gate_bias,
            self.counters,
            self.counts,
            TOPK,
            ROUTE_SCALE,
            self.bounds,
            plan,
            self.w13_amax,
            self.w13_denom,
            is_padding,
        )
        src2dst, gammas, rows, tiles = routing
        gate_up = self._gemm(quantized, "w13", tiles, plan, 0)
        m = plan.max_ctas
        activated = swiglu_quantize(
            gate_up,
            gammas,
            GATE_CAP,
            UP_CAP,
            (rows, tiles[2 * m + 2 :], tiles[:m]),
            plan.tile,
            self.w2_amax,
            self.w2_denom,
        )
        del gate_up
        down = self._gemm(activated, "w2", tiles, plan, 1)
        return combine(down, src2dst, TOPK, x.dtype)


def load_cold_layers(model_dir: str, placement: dict, backend: str, dev: torch.device):
    with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]

    def read_tensor(name: str) -> torch.Tensor:
        shard = weight_map[name]
        with safe_open(os.path.join(model_dir, shard), framework="pt", device="cpu") as sf:
            return sf.get_tensor(name)

    layers_cfg = []
    for k, row in sorted(placement["layers"].items(), key=lambda kv: int(kv[0])):
        if row.get("cold"):
            layers_cfg.append((int(k), row))

    def load_one_cpu(item):
        layer, row = item
        nvfp4 = row["quant"] == "nvfp4"
        hot, cold, spill = row["hot"], row["cold"], row["spill"]
        perm = torch.tensor(hot + cold + spill, dtype=torch.long)
        cold_idx = torch.tensor(cold, dtype=torch.long)
        pre = f"model.llm.layers.{layer}.mlp"
        data = {
            "layer": layer,
            "nvfp4": nvfp4,
            "start_cold": len(hot),
            "n_cold": len(cold),
            "gate_weight": read_tensor(f"{pre}.gate.weight")[perm].contiguous(),
            "gate_bias": read_tensor(f"{pre}.gate.bias")[perm].contiguous(),
            "w13_weight": read_tensor(f"{pre}.experts.w13_weight")[cold_idx].contiguous(),
            "w13_scale": read_tensor(f"{pre}.experts.w13_weight_scale")[cold_idx].contiguous(),
            "w2_weight": read_tensor(f"{pre}.experts.w2_weight")[cold_idx].contiguous(),
            "w2_scale": read_tensor(f"{pre}.experts.w2_weight_scale")[cold_idx].contiguous(),
        }
        if nvfp4:
            data["w13_amax"] = read_tensor(f"{pre}.experts.w13_weight_amax")[cold_idx].contiguous()
            data["w13_denom"] = read_tensor(f"{pre}.experts.w13_weight_outer_scale_denominator").contiguous()
            data["w2_amax"] = read_tensor(f"{pre}.experts.w2_weight_amax")[cold_idx].contiguous()
            data["w2_denom"] = read_tensor(f"{pre}.experts.w2_weight_outer_scale_denominator").contiguous()
        else:
            data["w13_amax"] = data["w13_denom"] = data["w2_amax"] = data["w2_denom"] = None
        return data

    cold_layers: dict[int, ColdLayer] = {}
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for data in pool.map(load_one_cpu, layers_cfg):
            def to_dev(t):
                return None if t is None else t.to(dev, non_blocking=False)

            cl = ColdLayer(
                layer=data["layer"],
                nvfp4=data["nvfp4"],
                start_cold=data["start_cold"],
                n_cold=data["n_cold"],
                gate_weight=to_dev(data["gate_weight"]),
                gate_bias=to_dev(data["gate_bias"]),
                w13_weight=to_dev(data["w13_weight"]),
                w13_scale=to_dev(data["w13_scale"]),
                w2_weight=to_dev(data["w2_weight"]),
                w2_scale=to_dev(data["w2_scale"]),
                w13_amax=to_dev(data["w13_amax"]),
                w13_denom=to_dev(data["w13_denom"]),
                w2_amax=to_dev(data["w2_amax"]),
                w2_denom=to_dev(data["w2_denom"]),
                backend=backend,
                device=dev,
            )
            cold_layers[data["layer"]] = cl
            for k in ("gate_weight", "gate_bias", "w13_weight", "w13_scale", "w2_weight", "w2_scale"):
                total_bytes += data[k].numel() * data[k].element_size()
            del data
    torch.cuda.empty_cache()
    return cold_layers, total_bytes / (1 << 30)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_dir")
    p.add_argument("placement_path")
    p.add_argument("channel_path")
    p.add_argument("--backend", choices=("triton", "humming"), default=os.environ.get("INKLING2_RTX_BACKEND", "triton"))
    a = p.parse_args()

    dev = torch.device("cuda", 0)
    cap = torch.cuda.get_device_capability(dev)
    if cap[0] != 12:
        raise SystemExit(f"INKLING2_SIDECAR: expected RTX PRO 6000 (SM 12.x), got {torch.cuda.get_device_name(dev)} {cap}")

    t0 = time.time()
    placement = json.load(open(a.placement_path))
    cold_layers, gib = load_cold_layers(a.model_dir, placement, a.backend, dev)
    mem_alloc = torch.cuda.memory_allocated(dev) / (1 << 30)
    print(
        f"INKLING2_SIDECAR loaded {len(cold_layers)} cold layers ({gib:.2f} GiB weights, {mem_alloc:.2f} GiB VRAM, "
        f"backend={a.backend}) in {time.time() - t0:.1f}s on {torch.cuda.get_device_name(dev)}",
        flush=True,
    )

    ch = open_channel(a.channel_path, create=True)
    hdr, pad_h, x_h, y_h = ch["hdr"], ch["pad"], ch["x"], ch["y"]
    x_d = torch.empty(MAXM, H, dtype=torch.bfloat16, device=dev)
    pad_d = torch.empty(MAXM, dtype=torch.uint8, device=dev)

    def run_request(layer: int, m: int, has_pad: int) -> None:
        x_d[:m].copy_(x_h[:m], non_blocking=True)
        is_padding = None
        if has_pad:
            pad_d[:m].copy_(pad_h[:m], non_blocking=True)
            is_padding = pad_d[:m].view(torch.bool)
        y = cold_layers[layer].forward(x_d[:m], is_padding)
        y_h[:m].copy_(y, non_blocking=True)

    graphs: dict[tuple[int, int, int], torch.cuda.CUDAGraph] = {}
    pool = torch.cuda.graph_pool_handle()
    stream = torch.cuda.Stream(dev)
    torch.cuda.set_stream(stream)

    # Warm up Triton kernels on one layer before accepting traffic so first decode step is fast.
    if cold_layers:
        first_layer = min(cold_layers)
        with torch.inference_mode():
            for wm in (1, 8, 16, 64):
                run_request(first_layer, wm, 0)
            stream.synchronize()
        print("INKLING2_SIDECAR warmup complete", flush=True)

    def serve(layer: int, m: int, has_pad: int) -> None:
        if m not in GRAPH_M:
            run_request(layer, m, has_pad)
            return
        key = (layer, m, has_pad)
        g = graphs.get(key)
        if g is None:
            run_request(layer, m, has_pad)
            stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream, pool=pool):
                run_request(layer, m, has_pad)
            graphs[key] = g
        g.replay()

    stop = False

    def _handle_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    hdr[REQ] = 0
    hdr[RESP] = 0
    hdr[ERR] = 0
    hdr[READY] = READY_MAGIC
    print(
        f"INKLING2_SIDECAR ACTIVE: serving {a.channel_path} on {torch.cuda.get_device_name(dev)}, "
        f"backend={a.backend}, CUDA graphs for M in {GRAPH_M}",
        flush=True,
    )

    last = 0
    served = 0
    stats = {"busy": 0.0, "idle": 0.0, "n": 0}
    t_done = time.perf_counter()

    with torch.inference_mode():
        while not stop:
            s = int(hdr[REQ])
            if s == 0:
                if last != 0 or int(hdr[RESP]) != 0:
                    last = 0
                    hdr[RESP] = 0
                continue
            if s == last:
                continue
            t_seen = time.perf_counter()
            layer, m, has_pad = int(hdr[LAYER]), int(hdr[M_]), int(hdr[PAD_FLAG])
            if layer not in cold_layers or not (0 < m <= MAXM):
                hdr[ERR] = s
                raise SystemExit(
                    f"INKLING2_SIDECAR: bad request seq {s}: layer={layer}, m={m}, has_pad={has_pad}"
                )
            serve(layer, m, has_pad)
            stream.synchronize()
            hdr[RESP] = s
            last = s
            served += 1
            now = time.perf_counter()
            if m <= 64:
                stats["busy"] += now - t_seen
                stats["idle"] += t_seen - t_done
                stats["n"] += 1
            t_done = now
            if served % 40000 == 0:
                n = max(stats["n"], 1)
                print(
                    f"INKLING2_SIDECAR served {served} reqs, {len(graphs)} graphs; "
                    f"decode avg {1e6 * stats['busy'] / n:.0f} us busy, "
                    f"{1e6 * stats['idle'] / n:.0f} us idle (n={stats['n']})",
                    flush=True,
                )
                stats = {"busy": 0.0, "idle": 0.0, "n": 0}


if __name__ == "__main__":
    main()
