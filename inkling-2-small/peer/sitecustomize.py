"""GB300 vLLM hook for Inkling 2 Small 3-tier expert split (GB300 HBM + RTX sidecar + Grace NVLink-C2C).

Loaded automatically through PYTHONPATH=/w/peer when INKLING2_PEER=1 (or INKLING2_ROUTE_OUT is set).

How it works (zero vLLM source edits):
  1. Intercepts Inkling2DecoderLayer / Inkling2MoE construction using INKLING2_PLACEMENT:
     - Unsplit layers (e.g., MXFP8 layers 40-47) stay 100% stock vLLM on GB300.
     - Split layers (e.g., NVFP4 layers 0-39) allocate only N_hot experts in GB300 HBM,
       allocate N_spill experts in pinned Grace anonymous mmap (NVLink-C2C UVA), skip N_cold
       experts (held by the RTX PRO 6000 sidecar), and permute gate.weight/bias so that
       [0..N_hot) = hot, [N_hot..N_hot+N_cold) = cold, [N_hot+N_cold..384) = spill.
  2. At forward() time on each split layer:
     - Sends input rows x (+ optional padding mask) to the RTX sidecar via pinned /dev/shm
       (2 Triton launches, zero host sync) BEFORE running GB300 routing so both GPUs overlap.
     - Runs vLLM native TRT-LLM-gen hot experts [0..N_hot) on GB300.
     - Runs pinned-Grace NVLink-C2C Triton NVFP4 spill experts [N_hot+N_cold..384) on GB300
       (exits immediately in ~2 us when zero spill experts are hit).
     - Waits for RTX cold partial sum via system-scope acquire spin and adds it into out.
  3. Every launch is host-sync-free and records cleanly into vLLM V2 FULL CUDA graphs and DSpark.
"""
from __future__ import annotations

import os

PEER = os.environ.get("INKLING2_PEER") == "1"
ROUTE_OUT = os.environ.get("INKLING2_ROUTE_OUT", "")

if PEER or ROUTE_OUT:
    import atexit
    import importlib.abc
    import importlib.util
    import json
    import sys
    import threading
    import time

    HERE = os.path.dirname(os.path.abspath(__file__))
    if HERE not in sys.path:
        sys.path.insert(0, HERE)

    MODEL_MOD = "vllm.models.inkling2.nvidia.model"
    MOE_MOD = "vllm.models.inkling2.nvidia.moe"
    RUNNERS = ("vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu_model_runner")

    _TLS = threading.local()
    GRACE_OVERLAP = os.environ.get("INKLING2_GRACE_OVERLAP", "0") == "1"
    STATE: dict = {"channel": None, "layers": {}, "counter": None, "placement": None, "grace_stream": None, "e_start": None, "e_done": None}

    if PEER:
        placement_path = os.environ.get("INKLING2_PLACEMENT", "")
        if not placement_path or not os.path.isfile(placement_path):
            raise RuntimeError(f"INKLING2_PEER=1 requires valid INKLING2_PLACEMENT (got {placement_path!r})")
        with open(placement_path) as _f:
            STATE["placement"] = json.load(_f)

    class _ShallowConfig:
        """Proxy around Inkling2ModelConfig overriding only n_routed_experts for Inkling2Experts."""

        def __init__(self, base, n_routed_experts: int):
            self._base = base
            self.n_routed_experts = n_routed_experts

        def __getattr__(self, name: str):
            return getattr(self._base, name)

    class _RouteCounter:
        """Counts original checkpoint expert IDs per layer split into decode vs prefill buckets."""

        EDGES = (8, 64, 512)
        DECODE_MAX = 64
        EVERY_S = 5.0

        def __init__(self, n_layers: int, n_experts: int, device):
            import torch

            self.E = n_experts
            self.counts = torch.zeros((len(self.EDGES) + 1, n_layers, n_experts), dtype=torch.int64, device=device)
            self.tokens = [[0] * n_layers for _ in range(len(self.EDGES) + 1)]
            self.ones = torch.ones(1 << 20, dtype=torch.int64, device=device)
            self.last = 0.0

        def record(self, layer_id: int, orig_ids) -> None:
            n = int(orig_ids.shape[0])
            b = sum(n > e for e in self.EDGES)
            flat = orig_ids.reshape(-1).long()
            valid = (flat >= 0) & (flat < self.E)
            if bool(valid.all()):
                self.counts[b, layer_id].index_add_(0, flat, self.ones[: flat.numel()])
            else:
                sel = flat[valid]
                self.counts[b, layer_id].index_add_(0, sel, self.ones[: sel.numel()])
            self.tokens[b][layer_id] += n
            now = time.monotonic()
            if now - self.last >= self.EVERY_S:
                self.last = now
                self.dump()

        def dump(self) -> None:
            rec = {
                "schema": "inkling2-route-counts-v2",
                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "bucket_edges": list(self.EDGES),
                "decode_max_tokens": self.DECODE_MAX,
                "n_experts": self.E,
                "tokens": self.tokens,
                "counts": self.counts.cpu().tolist(),
            }
            tmp = ROUTE_OUT + ".tmp"
            with open(tmp, "w") as f:
                json.dump(rec, f)
            os.replace(tmp, ROUTE_OUT)

    def _patch_model(mod) -> None:
        cls = mod.Inkling2DecoderLayer
        if getattr(cls, "_inkling2_peer_patched", False):
            return
        orig_init = cls.__init__

        def wrapped_init(self, config, layer_id: int, *args, **kwargs):
            prev = getattr(_TLS, "layer_id", None)
            _TLS.layer_id = int(layer_id)
            try:
                orig_init(self, config, layer_id, *args, **kwargs)
            finally:
                _TLS.layer_id = prev

        cls.__init__ = wrapped_init
        cls._inkling2_peer_patched = True

    def _patch_moe(mod) -> None:
        import torch
        import vllm.envs as envs
        from vllm.forward_context import get_forward_context, is_forward_context_available
        from vllm.model_executor.utils import set_weight_attrs

        cls = mod.Inkling2MoE
        if getattr(cls, "_inkling2_peer_patched", False):
            return
        orig_init = cls.__init__
        orig_forward = cls.forward

        def wrapped_init(self, config, quant_format, visit_ids=(0,)):
            layer_id = getattr(_TLS, "layer_id", None)
            placement = STATE["placement"]
            row = placement["layers"].get(str(layer_id)) if (placement is not None and layer_id is not None) else None
            is_split = bool(row is not None and (row.get("cold") or row.get("spill")))
            if not is_split:
                orig_init(self, config, quant_format, visit_ids)
                self._inkling_layer = layer_id
                self._inkling_split = False
                self._inkling_has_cold = False
                self._inkling_inv_perm = None
                if layer_id is not None:
                    STATE["layers"][layer_id] = self
                return

            if quant_format != "nvfp4":
                raise RuntimeError(f"INKLING2_PEER: split layer {layer_id} has quant_format={quant_format!r}; expected nvfp4")

            hot = list(row["hot"])
            cold = list(row["cold"])
            spill = list(row["spill"])
            perm = hot + cold + spill
            n_experts = config.n_routed_experts
            if sorted(perm) != list(range(n_experts)):
                raise RuntimeError(f"INKLING2_PEER: layer {layer_id} placement is not a partition of 0..{n_experts - 1}")

            torch.nn.Module.__init__(self)
            assert config.n_shared_experts == 0
            self.gate = mod.Inkling2Gate(config)
            self.experts = mod.Inkling2Experts(_ShallowConfig(config, len(hot)), quant_format)
            self.routing_captures = torch.nn.ModuleList(
                mod.Inkling2RoutingCapture(visit) for visit in visit_ids
            )
            self.register_buffer(
                "all_experts",
                torch.tensor([0, n_experts], dtype=torch.int32),
                persistent=False,
            )

            self._inkling_layer = layer_id
            self._inkling_split = True
            self._inkling_has_cold = len(cold) > 0
            self._inkling_row = row
            self._inkling_perm = perm

            inv_perm = [0] * n_experts
            for new_i, orig_i in enumerate(perm):
                inv_perm[new_i] = orig_i
            self.register_buffer(
                "_inkling_inv_perm",
                torch.tensor(inv_perm, dtype=torch.int32),
                persistent=False,
            )

            perm_idx = torch.tensor(perm, dtype=torch.long, device="cpu")
            hot_idx = torch.tensor(hot, dtype=torch.long, device="cpu")
            spill_idx = torch.tensor(spill, dtype=torch.long, device="cpu")

            # Permute router gate weights & bias at load time so hot/cold/spill are contiguous ranges.
            for pname in ("weight", "bias"):
                param = getattr(self.gate, pname)
                orig_loader = getattr(param, "weight_loader")

                def _gate_loader(p, loaded, _orig=orig_loader, _idx=perm_idx):
                    _orig(p, loaded[_idx.to(loaded.device)].contiguous())

                param.weight_loader = _gate_loader

            # Allocate Grace pinned-memory tier for spill experts (if any).
            grace = None
            if spill:
                from grace_moe import GraceNVFP4Tier

                dev = self.experts.w13_weight.device
                grace = GraceNVFP4Tier(
                    num_experts=len(spill),
                    start_id=len(hot) + len(cold),
                    hidden=config.hidden_size,
                    inter=config.intermediate_size,
                    topk=config.num_experts_per_tok,
                    gate_cap=config.mlp_gate_softcap,
                    up_cap=config.mlp_up_softcap,
                    device=dev,
                )
            self._grace = grace

            # Wrap per-expert parameter loaders: hot -> GB300 HBM (shuffled/swizzled), spill -> pinned Grace Humming UVA, cold -> skipped.
            for pname in (
                "w13_weight",
                "w13_weight_scale",
                "w2_weight",
                "w2_weight_scale",
                "w13_weight_amax",
                "w2_weight_amax",
            ):
                param = getattr(self.experts, pname)
                orig_loader = getattr(param, "weight_loader")

                def _exp_loader(
                    p,
                    loaded,
                    _orig=orig_loader,
                    _hot=hot_idx,
                    _spill=spill_idx,
                    _grace=grace,
                    _name=pname,
                ):
                    if _hot.numel() > 0:
                        _orig(p, loaded[_hot.to(loaded.device)].contiguous())
                    if _grace is not None and _spill.numel() > 0:
                        _grace.stage_tensor(_name, loaded[_spill.to(loaded.device)].cpu())

                param.weight_loader = _exp_loader

            STATE["layers"][layer_id] = self

        def wrapped_forward(self, x, reduce=True, push=None, lora=None, pass_idx=0):
            counter = STATE.get("counter")
            if counter is not None and self._inkling_layer is not None:
                ids = self.routed_expert_ids(x.contiguous())
                if self._inkling_inv_perm is not None:
                    ids = self._inkling_inv_perm[ids.long()]
                counter.record(self._inkling_layer, ids)

            if not getattr(self, "_inkling_split", False):
                return orig_forward(self, x, reduce=reduce, push=push, lora=lora, pass_idx=pass_idx)

            capture_fn = self.routing_captures[pass_idx].capture_fn
            if capture_fn is not None:
                ids = self.routed_expert_ids(x.contiguous())
                capture_fn(self._inkling_inv_perm[ids.long()])
            if lora is not None:
                raise NotImplementedError("Inkling2 NVFP4 split experts do not support expert LoRA")
            if push is not None or not reduce:
                raise NotImplementedError("INKLING2_PEER supports TP=1 (reduce=True, push=None)")

            x = x.contiguous()
            is_padding = None
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                is_padding = get_forward_context().is_padding

            ch = STATE.get("channel")
            send_cold = self._inkling_has_cold and ch is not None
            if send_cold:
                ch.send(x, self._inkling_layer, is_padding)

            gate, experts = self.gate, self.experts
            grace_out = None
            overlap = GRACE_OVERLAP and self._grace is not None
            if overlap:
                cur_stream = torch.cuda.current_stream(x.device)
                g_stream = STATE["grace_stream"]
                if g_stream is None:
                    g_stream = torch.cuda.Stream(x.device)
                    STATE["grace_stream"] = g_stream
                    STATE["e_start"] = torch.cuda.Event()
                    STATE["e_done"] = torch.cuda.Event()
                e_start, e_done = STATE["e_start"], STATE["e_done"]
                e_start.record(cur_stream)
                g_stream.wait_event(e_start)
                _, denom13 = experts.scales("w13")
                _, denom2 = experts.scales("w2")
                with torch.cuda.stream(g_stream):
                    grace_out = self._grace.forward_add(
                        x,
                        gate.weight,
                        gate.bias,
                        gate.route_scale,
                        denom13,
                        denom2,
                        None,
                        is_padding,
                    )
                    e_done.record(g_stream)

            plan = experts.plan(x.shape[0])
            routing, quantized = mod.route(
                x,
                gate.weight,
                gate.bias,
                gate.counters,
                experts.counts,
                gate.topk,
                gate.route_scale,
                experts.expert_bounds,
                plan,
                *experts.scales("w13"),
                is_padding,
            )
            out = experts(x, routing, quantized, plan, True, None)

            if overlap:
                cur_stream.wait_event(e_done)
                out.add_(grace_out)
            elif self._grace is not None:
                _, denom13 = experts.scales("w13")
                _, denom2 = experts.scales("w2")
                self._grace.forward_add(
                    x,
                    gate.weight,
                    gate.bias,
                    gate.route_scale,
                    denom13,
                    denom2,
                    out,
                    is_padding,
                )

            if send_cold:
                ch.wait_add(out)

            return out

        cls.__init__ = wrapped_init
        cls.forward = wrapped_forward
        cls._inkling2_peer_patched = True

    def _connect_channel(dev) -> None:
        from channel import ERR, READY, READY_MAGIC, GB300Side

        path = os.environ.get("INKLING2_CHANNEL", "")
        if not path:
            if any(m._inkling_has_cold for m in STATE["layers"].values()):
                raise RuntimeError("INKLING2_PEER: placement has cold experts but INKLING2_CHANNEL is unset")
            return
        deadline = time.monotonic() + float(os.environ.get("INKLING2_SIDECAR_WAIT_S", "240"))
        while not os.path.exists(path):
            if time.monotonic() > deadline:
                raise RuntimeError(f"INKLING2_PEER: channel {path} did not appear")
            time.sleep(0.2)
        ch = GB300Side(path, dev)
        while int(ch.cpu["hdr"][READY]) != READY_MAGIC:
            if time.monotonic() > deadline:
                raise RuntimeError(f"INKLING2_PEER: sidecar never marked {path} ready")
            time.sleep(0.2)
        STATE["channel"] = ch

        def _watchdog():
            hdr = ch.cpu["hdr"]
            while True:
                time.sleep(0.5)
                err = int(hdr[ERR])
                if err != 0:
                    print(f"INKLING2_PEER FATAL: sidecar error/timeout at seq {err}; aborting", flush=True)
                    os._exit(1)

        threading.Thread(target=_watchdog, name="inkling2-peer-watchdog", daemon=True).start()

    def _selfcheck(runner) -> None:
        """Verify live 3-tier split on layer 0 matches an unsplit native reference from safetensors."""
        if os.environ.get("INKLING2_SELFCHECK", "1") == "0":
            return
        split_ids = sorted(i for i, m in STATE["layers"].items() if getattr(m, "_inkling_split", False))
        if not split_ids:
            return
        layer_id = split_ids[0]
        m = STATE["layers"][layer_id]
        model_dir = runner.vllm_config.model_config.model
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if not os.path.isfile(idx_path):
            return
        import torch
        from safetensors import safe_open
        from vllm.models.inkling2.nvidia import moe as moe_mod

        dev = runner.device
        with open(idx_path) as f:
            wmap = json.load(f)["weight_map"]

        def rd(name: str) -> torch.Tensor:
            with safe_open(os.path.join(model_dir, wmap[name]), framework="pt", device="cpu") as sf:
                return sf.get_tensor(name)

        cfg = runner.vllm_config.model_config.hf_text_config
        pre = f"model.llm.layers.{layer_id}.mlp"
        with torch.inference_mode():
            # Build one temporary unsplit native layer-0 on GB300 (384 NVFP4 experts ~ 6.4 GiB) to check exact parity.
            ref = moe_mod.Inkling2MoE.__new__(moe_mod.Inkling2MoE)
            torch.nn.Module.__init__(ref)
            ref.gate = moe_mod.Inkling2Gate(cfg).to(dev)
            ref.experts = moe_mod.Inkling2Experts(cfg, "nvfp4").to(dev)
            ref.routing_captures = torch.nn.ModuleList([moe_mod.Inkling2RoutingCapture(0)])
            ref.register_buffer("all_experts", torch.tensor([0, cfg.n_routed_experts], dtype=torch.int32, device=dev), persistent=False)
            ref._inkling_layer = None
            ref._inkling_split = False
            ref._inkling_inv_perm = None
            ref.gate.weight.weight_loader(ref.gate.weight, rd(f"{pre}.gate.weight"))
            ref.gate.bias.weight_loader(ref.gate.bias, rd(f"{pre}.gate.bias"))
            for pname in (
                "w13_weight", "w13_weight_scale", "w13_weight_amax", "w13_weight_outer_scale_denominator",
                "w2_weight", "w2_weight_scale", "w2_weight_amax", "w2_weight_outer_scale_denominator",
            ):
                p = getattr(ref.experts, pname)
                p.weight_loader(p, rd(f"{pre}.experts.{pname}"))

            g = torch.Generator(device=dev).manual_seed(42)
            x = torch.randn((4, cfg.hidden_size), dtype=torch.bfloat16, device=dev, generator=g) * 0.25
            y_ref = ref(x).float()
            y_split = m(x).float()
            torch.cuda.synchronize()
            diff = (y_split - y_ref).abs()
            max_abs = float(diff.max().item())
            ref_norm = float(y_ref.norm().item())
            rel_l2 = float((y_split - y_ref).norm().item()) / max(ref_norm, 1e-8)
            cos = float(torch.nn.functional.cosine_similarity(y_split.flatten(), y_ref.flatten(), dim=0).item())
            del ref
            torch.cuda.empty_cache()
        print(
            f"INKLING2_PEER SELFCHECK layer={layer_id}: max_abs={max_abs:.5f} rel_l2={rel_l2:.6f} cos={cos:.6f}",
            flush=True,
        )
        if cos < 0.999 or rel_l2 > 0.03:
            raise RuntimeError(
                f"INKLING2_PEER SELFCHECK FAILED on layer {layer_id}: max_abs={max_abs:.5f} rel_l2={rel_l2:.6f} cos={cos:.6f}"
            )

    def _patch_runner(mod) -> None:
        cls = mod.GPUModelRunner
        if getattr(cls, "_inkling2_peer_patched", False):
            return
        orig_load = cls.load_model

        def wrapped_load(self, *args, **kwargs):
            result = orig_load(self, *args, **kwargs)
            import torch

            dev = self.device
            if PEER:
                cap = torch.cuda.get_device_capability(dev)
                if cap[0] != 10:
                    raise RuntimeError(f"INKLING2_PEER: expected GB300 (SM 10.x), got {torch.cuda.get_device_name(dev)} {cap}")
                _connect_channel(dev)
                split_n = sum(1 for m in STATE["layers"].values() if getattr(m, "_inkling_split", False))
                unsplit_n = sum(1 for m in STATE["layers"].values() if not getattr(m, "_inkling_split", False))
                p = STATE["placement"]["meta"]
                c = p["counts"]
                print(
                    f"INKLING2_PEER ACTIVE: {split_n} split layers ({c['gb300_nvfp4']} GB300 / "
                    f"{c['rtx_nvfp4']} RTX / {c['grace_nvfp4']} Grace) + {unsplit_n} full GB300 layers "
                    f"on {torch.cuda.get_device_name(dev)}",
                    flush=True,
                )
                _selfcheck(self)
            if ROUTE_OUT:
                cfg = self.vllm_config.model_config.hf_text_config
                counter = _RouteCounter(cfg.num_hidden_layers, cfg.n_routed_experts, dev)
                STATE["counter"] = counter
                atexit.register(counter.dump)
                print(
                    f"INKLING2_ROUTE ACTIVE: counting {cfg.num_hidden_layers} layers x {cfg.n_routed_experts} experts -> {ROUTE_OUT}",
                    flush=True,
                )
            return result

        cls.load_model = wrapped_load
        cls._inkling2_peer_patched = True

    PATCHES = {MODEL_MOD: _patch_model, MOE_MOD: _patch_moe, **{r: _patch_runner for r in RUNNERS}}

    class _Hook(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in PATCHES:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(name)
            finally:
                sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None:
                return None
            exec_module = spec.loader.exec_module

            def wrapped(module, _exec=exec_module, _fn=PATCHES[name]):
                _exec(module)
                _fn(module)

            spec.loader.exec_module = wrapped
            return spec

    for _name, _fn in PATCHES.items():
        if _name in sys.modules:
            _fn(sys.modules[_name])
    sys.meta_path.insert(0, _Hook())
