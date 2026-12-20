"""suffix: copy (suffix-match) drafting on top of DSpark, with a wide verify for batch-1 copy runs.

Agentic outputs re-emit text that is already in the context (edit old/new strings, file bodies, paths, commands).
At batch 1 this component drafts such runs by copying from the request's own history, on the GPU, every step
(a device mirror of the history, brute-force longest-suffix match over every position: ~9 us at 512K tokens,
~22 us GPU per step in total with the chain, one-hot q rows and the flag copy):

A solo proposal can copy up to 31 tokens after a suffix match of at least 16 tokens. For shorter
matches, the drafter can extend DSpark's proposal with a matching continuation from the history.
The scheduler uses the previous match length to request wide verification at 24 or more tokens.
It checks both the request ID and its slot before trusting the GPU flag. A shared proposal
invalidates the mirror. The scheduler never grows a request's allocated draft placeholders.

Copied tokens use one-hot draft probabilities in the rejection sampler. In greedy decoding a
copied token is accepted only when it matches the target argmax.

The recipe reserves 31 draft slots for a single request and captures a wide 1 x 32 graph.
DSpark itself has seven positions. For normal solo steps DynK chooses 3, 5 or 7 drafts using
the request's acceptance history, a global prior and measured step times. The early decision
can shorten the Markov loop. Shared batches use DSpark alone, with five drafts at 2-8 requests
and three at 9 or more.
"""

from __future__ import annotations

import statistics
import sys
import time
from collections import deque

try:
    from fastpath_hook import register
except ImportError:  # imported directly by tests
    def register(component, target):
        return lambda fn: fn

WIDTH = 32
TRIGGER = 24
GPU_TH = 16
NORMAL_K = 5
LOG_EVERY = 20000
MIRROR_SIDE = True
K_WIDE = WIDTH - 1
DSPARK_K = 7  # the 1017 checkpoint's dspark_block_size
DYNK_LO = 5
DYNK = True
DYNK_COST = "auto"
DYNK_DECAY = 0.9
DYNK_N0 = 4.0
DYNK_PRIOR = (2.6, 0.3, 1.15)
DYNK_EXPLORE = 16
DYNK_OPTIMISM = 0.2
DYNK_EXPLORE_LO = 64
DYNK_EARLY = True  # decide in propose(), short Markov loop on K_LO
DYNK_BLOCK5 = False
BLOCK5_CHECK = False

# Shared between the scheduler and the model runner, which run in the same EngineCore process (TP1, uniproc).
STATE: dict = {"runner": None, "drafter": None, "wide_steps": 0, "normal_steps": 0,
               # W6_DYNK_EARLY: the width decided by the last propose() for the next schedule (req_id, k), and
               # counters: decisions applied, K_LO decisions (short Markov loop), wide steps ruled out, fallbacks
               "early": None, "proposed": None, "early_on": True, "early_used": 0, "early_lo": 0,
               "early_fallback": 0, "short_runs": 0, "block5_chk": None}


def _log(msg: str) -> None:
    sys.stderr.write(f"DS41_FASTPATH suffix: {msg}\n")


class _Req:
    """Per-request evidence for 3-arm {3, 5, 7} adaptive K (right-censored survival expectations)."""

    __slots__ = ("w", "m3", "f3", "tw35", "tg35", "tf5", "tw57", "tg57", "lo_run", "hi_run")

    def __init__(self, w: float = 0.0, m3: float = 0.0, f3: float = 0.0,
                 tw35: float = 0.0, tg35: float = 0.0, tf5: float = 0.0,
                 tw57: float = 0.0, tg57: float = 0.0):
        self.w, self.m3, self.f3 = w, m3, f3
        self.tw35, self.tg35, self.tf5 = tw35, tg35, tf5
        self.tw57, self.tg57 = tw57, tg57
        self.lo_run = self.hi_run = 0


class DynK:
    """Per-request 3-arm choice among {3, 5, 7} drafts for batch-1 normal steps using empirical step latencies."""

    ARMS = (3, 5, 7)

    def __init__(self, lo: int, hi: int, cost: str, decay: float, n0: float, prior: tuple[float, float, float],
                 explore: int = 16, tail_decay: float = 0.9, tail_n0: float = 4.0, glob_tail_decay: float = 0.98,
                 glob_tail_n0: float = 4.0, optimism: float = 0.2, explore_lo: int = 64, cost_window: int = 64):
        self.lo, self.mid, self.hi = 3, 5, 7
        self.decay, self.n0 = decay, n0
        self.explore, self.tail_decay, self.tail_n0 = explore, tail_decay, tail_n0
        self.explore_lo = explore_lo
        self.glob_tail_decay, self.glob_tail_n0, self.optimism = glob_tail_decay, glob_tail_n0, optimism
        self.auto = True
        self.fixed_ratio = 1.07
        self.g35_prior = 1.10
        self.p5g3_prior = 0.45
        self.g57_prior = 1.15
        self.glob = _Req(8.0, 1.85 * 8.0, 0.50 * 8.0)
        self.reqs: dict[str, _Req] = {}
        self.step_us = {3: 0.0, 5: 0.0, 7: 0.0}
        self.step_n = {3: 0, 5: 0, 7: 0}
        self.step_win = {k: deque(maxlen=cost_window) for k in self.ARMS}
        self.rejected = 0
        self.chosen = {3: 0, 5: 0, 7: 0}
        self.explored = 0
        self.explored_lo = 0
        self.last_t: float | None = None

    def _tail35(self, r: _Req, g_samp: float | None, f5_samp: float | None) -> None:
        for e, d, w in ((r, self.tail_decay, 1.0), (self.glob, self.glob_tail_decay, 0.25)):
            if g_samp is not None:
                e.tw35 = d * e.tw35 + 1.0
                e.tg35 = d * e.tg35 + g_samp
                e.tf5 = d * e.tf5 + f5_samp
            else:
                e.tw35 += self.optimism * w
                e.tg35 += self.optimism * w * self.g35_prior
                e.tf5 += self.optimism * w * self.p5g3_prior

    def _tail57(self, r: _Req, g_samp: float | None) -> None:
        for e, d, w in ((r, self.tail_decay, 1.0), (self.glob, self.glob_tail_decay, 0.25)):
            if g_samp is not None:
                e.tw57 = d * e.tw57 + 1.0
                e.tg57 = d * e.tg57 + g_samp
            else:
                e.tw57 += self.optimism * w
                e.tg57 += self.optimism * w * self.g57_prior

    def observe(self, req_id: str, k: int, a: int) -> None:
        if k not in self.ARMS:
            return
        a = max(0, min(a, k))
        r = self.reqs.get(req_id)
        if r is None:
            r = self.reqs[req_id] = _Req()
        hit3 = 1.0 if a >= 3 else 0.0
        for e, d in ((r, self.decay), (self.glob, 0.998)):
            e.w = d * e.w + 1.0
            e.m3 = d * e.m3 + min(a, 3)
            e.f3 = d * e.f3 + hit3
        if a >= 3:
            if k >= 5:
                self._tail35(r, float(min(a, 5) - 3), 1.0 if a >= 5 else 0.0)
            else:
                self._tail35(r, None, None)
        if a >= 5:
            if k == 7:
                self._tail57(r, float(min(a, 7) - 5))
            else:
                self._tail57(r, None)

    def observe_interval(self, k: int | None, now: float) -> None:
        last, self.last_t = self.last_t, (now if k is not None else None)
        if k not in self.step_us or last is None:
            return
        us = (now - last) * 1e6
        win = self.step_win[k]
        if us > 200_000 or (len(win) >= 16 and us > 1.5 * self.step_us[k]):
            self.rejected += 1
            return
        win.append(us)
        self.step_n[k] += 1
        self.step_us[k] = statistics.median(win)

    def costs(self) -> tuple[float, float, float]:
        c5 = 1.0
        if self.step_n[5] >= 16 and self.step_us[5] > 0:
            c3 = min(max(self.step_us[3] / self.step_us[5], 0.75), 1.05) if self.step_n[3] >= 16 else 0.94
            c7 = min(max(self.step_us[7] / self.step_us[5], 1.00), 1.40) if self.step_n[7] >= 16 else 1.07
        else:
            c3, c7 = 0.94, 1.07
        return c3, c5, c7

    def ratio(self) -> float:
        return self.costs()[2]

    def estimates(self, req_id: str) -> tuple[float, float, float, float, float]:
        gl, ng = self.glob, self.glob_tail_n0
        gm3 = gl.m3 / gl.w
        gf3 = gl.f3 / gl.w
        gg35 = (gl.tg35 + ng * self.g35_prior) / (gl.tw35 + ng)
        gp5g3 = (gl.tf5 + ng * self.p5g3_prior) / (gl.tw35 + ng)
        gg57 = (gl.tg57 + ng * self.g57_prior) / (gl.tw57 + ng)
        r = self.reqs.get(req_id)
        if r is None:
            return gm3, gf3, gg35, gp5g3, gg57
        n0, nt = self.n0, self.tail_n0
        m3 = (r.m3 + n0 * gm3) / (r.w + n0)
        f3 = (r.f3 + n0 * gf3) / (r.w + n0)
        g35 = (r.tg35 + nt * gg35) / (r.tw35 + nt)
        p5g3 = (r.tf5 + nt * gp5g3) / (r.tw35 + nt)
        g57 = (r.tg57 + nt * gg57) / (r.tw57 + nt)
        return m3, f3, g35, p5g3, g57

    def choose(self, req_id: str) -> int:
        m3, f3, g35, p5g3, g57 = self.estimates(req_id)
        c3, c5, c7 = self.costs()
        e3 = 1.0 + m3
        e5 = e3 + f3 * g35
        e7 = e5 + f3 * p5g3 * g57
        rates = ((3, e3 / c3), (5, e5 / c5), (7, e7 / c7))
        k = max(rates, key=lambda kv: kv[1])[0]
        r = self.reqs.get(req_id)
        if r is not None:
            if k < 7:
                r.lo_run += 1
                if self.explore and r.lo_run >= self.explore:
                    k = 5 if k == 3 else 7
                    self.explored += 1
                    r.lo_run = 0
            else:
                r.lo_run = 0
            if k > 3:
                r.hi_run += 1
                if self.explore_lo and r.hi_run >= self.explore_lo:
                    k = 3 if k == 5 else 5
                    self.explored_lo += 1
                    r.hi_run = 0
            else:
                r.hi_run = 0
        self.chosen[k] += 1
        return k

    def prune(self, live) -> None:
        for rid in [r for r in self.reqs if r not in live]:
            del self.reqs[rid]

    def summary(self) -> str:
        c3, c5, c7 = self.costs()
        return (f"dynamic K3: chose 3 x{self.chosen[3]}, 5 x{self.chosen[5]}, 7 x{self.chosen[7]} "
                f"(explore {self.explored} up, {self.explored_lo} down; rejected {self.rejected}); "
                f"step us 3: {self.step_us[3]:.0f} (n {self.step_n[3]}), "
                f"5: {self.step_us[5]:.0f} (n {self.step_n[5]}), "
                f"7: {self.step_us[7]:.0f} (n {self.step_n[7]}); "
                f"costs ({c3:.3f}, {c5:.3f}, {c7:.3f})"
                + (f"; early {STATE['early_used']} (lo {STATE['early_lo']}, fb {STATE['early_fallback']}, "
                   f"on {STATE['early_on']})" if DYNK_EARLY else ""))

DYN = DynK(DYNK_LO, DSPARK_K, DYNK_COST, DYNK_DECAY, DYNK_N0, DYNK_PRIOR, DYNK_EXPLORE,
           optimism=DYNK_OPTIMISM, explore_lo=DYNK_EXPLORE_LO) if DYNK else None


def widen_schedule(schedule: list, k_wide: int, normal_k: int) -> list:
    """[[1,4,5],...] -> [[1,1,k_wide],[2,4,5],...]: batch 1 gets its own entry, other batch sizes keep theirs."""
    out = []
    for lo, hi, k in sorted(([int(a), int(b), int(c)] for a, b, c in schedule), key=lambda e: e[0]):
        if lo == 1:
            out.append([1, 1, k_wide])
            if hi > 1:
                out.append([2, hi, k])
        else:
            out.append([lo, hi, k])
    if not out or out[0][0] != 1:
        out.insert(0, [1, 1, k_wide])
    return out


@register("suffix", "vllm.engine.arg_utils")
def patch_engine_args(module) -> None:
    """Size the speculative config for the wide width: K drafts max, batch-1 schedule entry K."""
    cls = module.EngineArgs
    orig = cls.create_speculative_config

    def create_speculative_config(self, target_model_config, target_parallel_config):
        sc = self.speculative_config
        if isinstance(sc, dict) and sc.get("method") == "dspark" and K_WIDE > DSPARK_K:
            sc = dict(sc)
            sched = sc.get("num_speculative_tokens_per_batch_size") or [[1, 1, NORMAL_K]]
            sc["num_speculative_tokens_per_batch_size"] = widen_schedule(sched, K_WIDE, NORMAL_K)
            sc["num_speculative_tokens"] = K_WIDE
            self.speculative_config = sc
            _log(f"speculative config: num_speculative_tokens {K_WIDE}, schedule "
                 f"{sc['num_speculative_tokens_per_batch_size']} (trigger {TRIGGER}, copy chain at {GPU_TH})")
        return orig(self, target_model_config, target_parallel_config)

    cls.create_speculative_config = create_speculative_config


@register("suffix", "vllm.v1.worker.gpu.cudagraph_utils")
def patch_cudagraph(module) -> None:
    """Capture the wide uniform-decode width only for one request (it is never scheduled for more)."""
    cls = module.CudaGraphManager if hasattr(module, "CudaGraphManager") else None
    if cls is None or not hasattr(cls, "_init_candidates"):
        _log("cudagraph manager not found; capturing every width the schedule implies")
        return
    orig = cls._init_candidates

    def _rebuild_candidates(self, module) -> None:
        # Fix vLLM v0.31.0 bug: building _candidates across interleaved uniform_token_count values causes
        # uniform=5/3 graphs to shadow uniform=7 (drafter C9/C13/C15-18/C20/C22 -> eager!) and uniform=6 to shadow
        # uniform=4 (target C15/C21). Build FULL candidate ranges independently per (uniform_token_count, loras).
        from itertools import groupby
        full_mode, pw_mode = module.CUDAGraphMode.FULL, module.CUDAGraphMode.PIECEWISE
        new_cands = {}
        full_descs = list(reversed(self._capture_descs.get(full_mode, [])))
        for loras in self.lora_capture_cases:
            ld = [d for d in full_descs if d.num_active_loras == loras]
            by_u = {}
            for d in ld:
                by_u.setdefault(d.uniform_token_count, []).append(d)
            for _u, udescs in by_u.items():
                udescs.sort(key=lambda d: d.num_tokens)
                start = 0
                for nt, grp in groupby(udescs, lambda d: d.num_tokens):
                    matching = list(grp)
                    for i in range(start, nt + 1):
                        new_cands.setdefault((i, loras), []).extend(matching)
                    start = nt + 1
        pw_descs = list(reversed(self._capture_descs.get(pw_mode, [])))
        for loras in self.lora_capture_cases:
            ld = [d for d in pw_descs if d.num_active_loras == loras]
            start = 0
            for nt, grp in groupby(ld, lambda d: d.num_tokens):
                matching = list(grp)
                for i in range(start, nt + 1):
                    new_cands.setdefault((i, loras), []).extend(matching)
                start = nt + 1
        self._candidates = new_cands

    def _init_candidates(self) -> None:
        orig(self)
        # 1) Drafter manager (DFlashCudaGraphManager): only ever dispatches uniform_token_count == decode_query_len (7).
        # Drop unused uniform=3/5 graphs and capture exact sizes covering C1..C32 (incl. 16x7=112, 24x7=168).
        if type(self).__name__ == "DFlashCudaGraphManager":
            full = module.CUDAGraphMode.FULL
            if self.cudagraph_mode and self.cudagraph_mode.decode_mode() == full:
                q = self.decode_query_len
                max_cg = self.compilation_config.max_cudagraph_capture_size
                req_grid = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32)
                descs = []
                for loras in self.lora_capture_cases:
                    for r in req_grid:
                        nt = r * q
                        if r <= self.max_num_reqs and nt <= max_cg:
                            descs.append(module.BatchExecutionDescriptor(
                                cg_mode=full, num_tokens=nt, num_reqs=r, uniform_token_count=q,
                                num_active_loras=loras,
                            ))
                descs.sort(key=lambda d: d.num_tokens, reverse=True)
                self._capture_descs = {full: descs}
                _rebuild_candidates(self, module)
                _log(f"DFlashCudaGraphManager fixed: {len(descs)} FULL uniform={q} graphs (reqs {[d.num_reqs for d in reversed(descs) if d.num_active_loras == 0]})")
            return
        wide = 1 + K_WIDE
        if getattr(self, "decode_query_len", None) != wide:
            return
        dropped = 0
        for mode, descs in list(self._capture_descs.items()):
            keep = [d for d in descs if not (d.uniform_token_count == wide and (d.num_reqs or 0) > 1)]
            dropped += len(descs) - len(keep)
            self._capture_descs[mode] = keep
        if dropped:
            _log(f"skipping {dropped} multi-request {wide}-row decode graphs")
        if DYNK:
            add_single_request_decode_graph(self, module, 4)
            add_single_request_decode_graph(self, module, 1 + DSPARK_K)
        _rebuild_candidates(self, module)

    def capture(self, *args, **kwargs):
        out = orig_capture(self, *args, **kwargs)
        if getattr(self, "decode_query_len", None) == 1 + K_WIDE:
            rows = sorted(d.uniform_token_count for d in self.graphs
                          if d.num_reqs == 1 and d.uniform_token_count and d.num_active_loras == 0)
            _log(f"captured FULL 1-request decode graphs: {', '.join(f'1 x {r}' for r in rows) or 'none'}")
        return out

    orig_capture = cls.capture
    cls._init_candidates = _init_candidates
    cls.capture = capture


def add_single_request_decode_graph(mgr, module, rows: int) -> None:
    """Add a FULL decode graph for exactly one request of `rows` tokens to a CudaGraphManager's capture list and to
    the dispatch candidates of key (rows, loras), ahead of any PIECEWISE candidate. Other keys never match it: a
    one-request batch of uniform `rows` tokens dispatches with num_tokens == rows."""
    mode = mgr.cudagraph_mode.decode_mode() if mgr.cudagraph_mode else None
    full = module.CUDAGraphMode.FULL
    if mode != full or not mgr.cudagraph_mode.separate_routine() or mgr.varlen_decode:
        _log(f"no separate FULL uniform-decode routine (mode {mgr.cudagraph_mode}); 1 x {rows} graph not added")
        return
    if rows > mgr.compilation_config.max_cudagraph_capture_size:
        _log(f"1 x {rows} exceeds the capture limit; not added")
        return
    added = 0
    for loras in mgr.lora_capture_cases:
        desc = module.BatchExecutionDescriptor(cg_mode=full, num_tokens=rows, num_reqs=1, uniform_token_count=rows,
                                               num_active_loras=loras)
        descs = mgr._capture_descs.setdefault(full, [])
        if desc in descs:
            continue
        descs.append(desc)
        descs.sort(key=lambda d: d.num_tokens, reverse=True)
        cands = mgr._candidates.setdefault((rows, loras), [])
        first_other = next((i for i, d in enumerate(cands) if d.cg_mode != full), len(cands))
        cands.insert(first_other, desc)
        added += 1
    _log(f"dynamic K: {'added' if added else 'already had'} the 1 x {rows} FULL decode graph")


@register("suffix", "vllm.v1.worker.gpu.model_runner")
def patch_runner(module) -> None:
    """Remember the runner so the drafter can read the request token history (all_token_ids, total_len)."""
    cls = module.GPUModelRunner
    orig = cls.__init__

    def __init__(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        STATE["runner"] = self

    cls.__init__ = __init__


def _dspark_view(vllm_config):
    """The same config with num_speculative_tokens = DSpark's trained block, for the drafter's own buffers."""
    import copy

    cfg = copy.copy(vllm_config)
    spec = copy.copy(vllm_config.speculative_config)
    object.__setattr__(spec, "num_speculative_tokens", DSPARK_K)
    object.__setattr__(cfg, "speculative_config", spec)
    return cfg


@register("suffix", "vllm.v1.worker.gpu.spec_decode.dspark.speculator")
def patch_dspark(module) -> None:
    """DSpark keeps its 5-token block; its draft rows grow to K; propose() appends the copy chain at batch 1."""
    import torch

    cls = module.DSparkSpeculator
    orig_init = cls.__init__
    orig_propose = cls.propose
    orig_icm = cls.init_cudagraph_manager
    orig_capture = cls.capture
    orig_ctx_rows = cls._num_graph_context_tokens

    def _short_attrs(self) -> dict:
        """The K_LO block's values of the attributes propose() / capture() read (W6_DYNK_BLOCK5)."""
        sa = getattr(self, "_w6_short_attrs", None)
        if sa is None:
            lo, dev = DYNK_LO, self.draft_tokens.device
            nq = lo if self.sample_from_anchor else 1 + lo
            sa = {"num_speculative_steps": lo, "num_query_per_req": nq,
                  "sample_col": torch.arange(lo, dtype=torch.int32, device=dev).repeat(self.max_num_reqs),
                  "_anchor_idx": torch.arange(self.max_num_reqs, dtype=torch.int64, device=dev) * nq,
                  "_step_cols": torch.arange(lo, dtype=torch.int32, device=dev),
                  "query_cudagraph_manager": self._w6_short_mgr}
            loop = getattr(self, "_w6_markov", None)
            if loop is not None:  # the fused Markov loop for a K_LO block (own slots / counters, same weights)
                sa["_w6_markov"] = type(loop)(loop.w1, loop.w2, self.max_num_reqs, lo)
            self._w6_short_attrs = sa
        return sa

    class _Short:
        """Swap the speculator into its K_LO block for one propose() or capture()."""

        def __init__(self, spec):
            self.spec, self.saved = spec, {}

        def __enter__(self):
            for k, v in _short_attrs(self.spec).items():
                self.saved[k] = getattr(self.spec, k)
                setattr(self.spec, k, v)
            return self

        def __exit__(self, *exc):
            for k, v in self.saved.items():
                setattr(self.spec, k, v)
            return False

    def init_cudagraph_manager(self, cudagraph_mode):
        orig_icm(self, cudagraph_mode)
        self._w6_short_mgr = None
        if not DYNK_BLOCK5 or getattr(self, "_w9", None) is None or self.num_speculative_steps <= DYNK_LO:
            return
        main = self.query_cudagraph_manager
        if main is None or not main.cudagraph_mode:
            _log("W6_DYNK_BLOCK5: the drafter runs without CUDA graphs; K_LO blocks off")
            return
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
        from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager

        nq = DYNK_LO if self.sample_from_anchor else 1 + DYNK_LO
        mgr = DFlashCudaGraphManager(self.vllm_config, self.device, main.cudagraph_mode, decode_query_len=nq)
        own = [d for d in mgr._candidates.get((nq, 0), []) if d.cg_mode == CUDAGraphMode.FULL and d.num_reqs == 1]
        desc = own[0] if own else BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=nq, num_reqs=1,
                                                            uniform_token_count=nq)
        mgr._capture_descs = {CUDAGraphMode.FULL: [desc]}  # one graph: 1 request x K_LO query tokens
        mgr._candidates = {(nq, 0): [desc]}
        self._w6_short_mgr = mgr
        self._w6_full_steps = self.num_speculative_steps

    def capture(self):
        orig_capture(self)
        if getattr(self, "_w6_short_mgr", None) is not None:
            with _Short(self):
                orig_capture(self)
            _log(f"W6_DYNK_BLOCK5: captured the 1 x {self._w6_short_attrs['num_query_per_req']} drafter graph for "
                 f"K_LO steps (Markov loop {'fused' if '_w6_markov' in self._w6_short_attrs else 'stock / W5'})")

    def _num_graph_context_tokens(self, num_reqs):
        full = getattr(self, "_w6_full_steps", None)
        if full is None:
            return orig_ctx_rows(self, num_reqs)
        # both block variants store K_HI + 1 context rows (the previous verify can have been K_HI)
        return min(num_reqs * (full + 1), self.max_num_tokens)

    def _propose_short(self, args, kwargs):
        """One K_LO-block propose; with W6_BLOCK5_CHECK the full block runs first and drafts 1..K_LO and their q
        rows are compared on the device."""
        lo = DYNK_LO
        if BLOCK5_CHECK:
            out = orig_propose(self, *args, **kwargs)
            d_full = self.draft_tokens[0, :lo].clone()
            q_full = self.draft_logits[0, :lo].clone() if self.draft_logits is not None else None
        with _Short(self):
            out = orig_propose(self, *args, **kwargs)
        STATE["short_runs"] += 1
        if BLOCK5_CHECK:
            chk = STATE["block5_chk"]
            if chk is None:
                chk = STATE["block5_chk"] = torch.zeros(3, dtype=torch.int64, device=self.draft_tokens.device)
            chk[0] += 1
            chk[1] += (self.draft_tokens[0, :lo] != d_full).any().to(torch.int64)
            if q_full is not None:
                chk[2] += (self.draft_logits[0, :lo].view(torch.int16) != q_full.view(torch.int16)).any().to(torch.int64)
            if STATE["short_runs"] % 512 == 0:
                _log(f"W6_BLOCK5_CHECK: K_LO block vs full block (steps, draft mismatches, q mismatches) "
                     f"{chk.tolist()}")
        return out

    def __init__(self, vllm_config, device):
        k_total = vllm_config.speculative_config.num_speculative_tokens
        self._w9_k = k_total
        if k_total <= DSPARK_K:
            orig_init(self, vllm_config, device)
            self._w9 = None
            _log(f"num_speculative_tokens {k_total} <= {DSPARK_K}: stock DSpark")
            return
        # The drafter (its buffers, CUDA graphs, attention builders and model) sees DSpark's 5-token block.
        orig_init(self, _dspark_view(vllm_config), device)
        # Rows the runner and the rejection sampler index: [max_num_reqs, K]. DSpark writes columns 0..4.
        self.draft_tokens = torch.zeros(self.max_num_reqs, k_total, dtype=torch.int64, device=device)
        self.draft_token_confidence_probs = torch.empty_like(self.draft_tokens, dtype=torch.float32)
        if self.draft_logits is not None:
            old = self.draft_logits
            new = torch.full((old.shape[0], k_total, old.shape[2]), float("-inf"), dtype=old.dtype, device=device)
            new[:, :DSPARK_K].copy_(old)
            self.draft_logits = new
            del old
        from w9_suffix_kernels import SuffixDrafter

        filler = int(getattr(self.draft_model_config.hf_config, "dspark_noise_token_id", 0))
        self._w9 = SuffixDrafter(self.max_num_reqs, k_total, DSPARK_K, filler, self.max_model_len, device)
        STATE["drafter"] = self._w9
        nbytes = 0 if self.draft_logits is None else self.draft_logits.numel() * self.draft_logits.element_size()
        _log(f"DSpark block {DSPARK_K}, draft rows {k_total}, draft-logits cache {nbytes:,} B")

    def propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
                num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds,
                dp_sync=None, dummy_run=False, skip_attn_for_dummy_run=False, mm_inputs=None, is_profile=False):
        w9 = getattr(self, "_w9", None)
        if w9 is not None and self.draft_logits is not None:
            w9.reset_onehot(self.draft_logits)
        runner = STATE["runner"]
        mirror_done = None
        if (w9 is not None and not dummy_run and not is_profile and runner is not None and input_batch.num_reqs == 1
                and MIRROR_SIDE and not torch.cuda.is_current_stream_capturing()):
            rs = runner.req_states
            slot = int(input_batch.idx_mapping_np[0])
            # last index the history can hold now: decode steps are bounded by the sequence-length upper bound, a
            # (chunked) prefill by the prompt already written to all_token_ids
            ub = max(int(input_batch.seq_lens_cpu_upper_bound[0]), int(rs.prefill_len.np[slot]) - 1)
            # the history window copy runs on a side stream under the drafter graph; joined before draft()
            mirror_done = w9.sync_mirror_async(rs.all_token_ids.gpu, input_batch.req_ids[0], slot, ub)
        loop = getattr(self, "_w6_markov", None)
        if DYN is not None and DYNK_EARLY and loop is not None and hasattr(loop, "set_active") and not dummy_run \
                and not is_profile and not torch.cuda.is_current_stream_capturing():
            early_decide(loop, w9, list(input_batch.req_ids[: input_batch.num_reqs]),
                         int(input_batch.idx_mapping_np[0]) if input_batch.num_reqs == 1 else None)
        short = (DYNK_BLOCK5 and getattr(self, "_w6_short_mgr", None) is not None and not dummy_run
                 and not is_profile and input_batch.num_reqs == 1 and STATE["early"] is not None
                 and STATE["early"][1] == DYNK_LO and not torch.cuda.is_current_stream_capturing())
        try:
            args = (input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states, num_sampled,
                    num_rejected, last_sampled, next_prefill_tokens, temperature, seeds)
            kwargs = dict(dp_sync=dp_sync, dummy_run=dummy_run, skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                          mm_inputs=mm_inputs, is_profile=is_profile)
            out = _propose_short(self, args, kwargs) if short else orig_propose(self, *args, **kwargs)
        finally:
            if mirror_done is not None:
                torch.cuda.current_stream().wait_event(mirror_done)
        if w9 is None or dummy_run or is_profile or runner is None:
            return out
        if input_batch.num_reqs != 1:
            w9.invalidate()
            STATE["last_drafted_k"] = 3 if input_batch.num_reqs >= 9 else 5
            return out
        STATE["last_drafted_k"] = STATE["early"][1] if STATE["early"] is not None else DSPARK_K
        rs = runner.req_states
        slot = int(input_batch.idx_mapping_np[0])
        ub = max(int(input_batch.seq_lens_cpu_upper_bound[0]), int(rs.prefill_len.np[slot]) - 1)
        if mirror_done is None:
            w9.sync_mirror(rs.all_token_ids.gpu, input_batch.req_ids[0], slot, ub)
        w9.draft(w9.mirror, w9.mirror_slot0, rs.total_len.gpu, input_batch.idx_mapping, self.draft_tokens[0],
                 self.draft_logits, ub + self._w9_k, GPU_TH)
        if LOG_EVERY and int(w9.stats_host[0]) // LOG_EVERY != STATE.get("logged", -1):
            STATE["logged"] = int(w9.stats_host[0]) // LOG_EVERY
            s = w9.stats_host.tolist()
            _log(f"batch-1 proposals {s[0]}, copy chains {s[1]}, extensions {s[2]}, mean match "
                 f"{s[3] / max(1, s[0]):.2f}; scheduled wide {STATE['wide_steps']}, normal {STATE['normal_steps']}")
        return out

    cls.__init__ = __init__
    cls.propose = propose
    if DYNK_BLOCK5:
        cls.init_cudagraph_manager = init_cudagraph_manager
        cls.capture = capture
        cls._num_graph_context_tokens = _num_graph_context_tokens


def early_decide(loop, w9, req_ids: list, slot: int | None) -> None:
    """W6_DYNK_EARLY, in propose() before the drafter runs: decide the batch-1 request's next width and set the fused
    Markov loop to that many positions (every position when no decision is made: batch > 1, a wide step may follow,
    early decisions off)."""
    n_run = loop.num_steps
    STATE["early"] = None
    STATE["proposed"] = frozenset(req_ids)
    STATE["early_capable"] = True
    if STATE["early_on"] and len(req_ids) == 1 and w9 is not None and slot is not None:
        if not (TRIGGER > 0 and int(w9.lflag_host[slot]) >= TRIGGER):  # a wide step may follow: full loop
            k = DYN.choose(req_ids[0])
            STATE["early"] = (req_ids[0], k)
            n_run = k
    loop.set_active(n_run)


def batch1_width(sched) -> int | None:
    """Drafts for the single running request's next step, or None when the step is not a batch-1 decode."""
    if len(sched.running) != 1 or len(sched.waiting) or len(getattr(sched, "skipped_waiting", ())):
        return None
    req = sched.running[0]
    if not req.spec_token_ids or req.is_prefill_chunk or getattr(req, "use_structured_output", False):
        return None
    early = None
    if DYN is not None and DYNK_EARLY and STATE["early_on"]:
        e = STATE["early"]
        if e is not None and e[0] == req.request_id:
            early = e[1]
            STATE["early_used"] += 1
            if early < DSPARK_K:  # the drafter ran only `early` Markov positions: verify exactly those
                STATE["early_lo"] += 1
                return early
        elif STATE.get("early_capable") and (STATE["proposed"] is None or req.request_id not in STATE["proposed"]):
            # a batch-1 decode whose drafts no propose() since the previous schedule produced: another engine
            # ordering, where a decision could pair with the wrong step
            STATE["early_on"] = False
            _log("W6_DYNK_EARLY: a batch-1 decode was scheduled before the propose() that drafts it; early "
                 "decisions off for this process (the Markov loop runs every position)")
    drafter, runner = STATE["drafter"], STATE["runner"]
    if drafter is not None and runner is not None and TRIGGER > 0:
        slot = runner.req_states.req_id_to_index.get(req.request_id)
        # A multi-request proposal invalidates the mirror but leaves its old copy flag in the slot.
        if (slot is not None and drafter.mirror_key == (req.request_id, slot)
                and int(drafter.lflag_host[slot]) >= TRIGGER):
            return K_WIDE
    if early is not None:
        return early
    if DYN is not None and DYNK_EARLY and STATE["early_on"]:
        STATE["early_fallback"] += 1
    return DYN.choose(req.request_id) if DYN is not None else NORMAL_K


def batch1_step_k(scheduler_output) -> int | None:
    """Drafts verified by a finished step if it was a one-request decode step (else None)."""
    nst = scheduler_output.num_scheduled_tokens
    if len(nst) != 1:
        return None
    (rid, n), = nst.items()
    spec = scheduler_output.scheduled_spec_decode_tokens.get(rid)
    if not spec or n != len(spec) + 1:
        return None
    return len(spec)


@register("suffix", "vllm.v1.core.sched.scheduler")
def patch_scheduler(module) -> None:
    """Narrow vLLM's draft placeholders to the width supported by the preceding proposal."""
    cls = module.Scheduler
    orig = cls.schedule

    def schedule(self, *args, **kwargs):
        if K_WIDE > DSPARK_K:
            cap_k = STATE.get("last_drafted_k", DSPARK_K)
            k = batch1_width(self)
            STATE["early"] = STATE["proposed"] = None  # a propose decision applies to the next schedule only
            if k is not None:
                # AsyncScheduler allocates 31 after a solo batch, only 3 or 5 after a shared one.
                # Never grow this request's budget even if the global proposal state lags.
                req = self.running[0]
                k = min(k, len(req.spec_token_ids))
                if k != K_WIDE and k > cap_k:
                    k = cap_k
                if len(req.spec_token_ids) != k:
                    req.spec_token_ids = [-1] * k
                STATE["wide_steps" if k == K_WIDE else "normal_steps"] += 1
            else:
                lim = min(NORMAL_K, cap_k)
                for req in self.running:
                    if len(req.spec_token_ids) > lim:
                        req.spec_token_ids = [-1] * lim
        return orig(self, *args, **kwargs)

    cls.schedule = schedule
    if DYN is None:
        return
    orig_stats = cls.make_spec_decoding_stats
    orig_update = cls.update_from_output

    def make_spec_decoding_stats(self, spec_decoding_stats, num_draft_tokens, num_accepted_tokens,
                                 num_invalid_spec_tokens, request_id):
        DYN.observe(request_id, int(num_draft_tokens), int(num_accepted_tokens))
        return orig_stats(self, spec_decoding_stats, num_draft_tokens, num_accepted_tokens, num_invalid_spec_tokens,
                          request_id)

    def update_from_output(self, scheduler_output, model_runner_output):
        DYN.observe_interval(batch1_step_k(scheduler_output), time.perf_counter())
        out = orig_update(self, scheduler_output, model_runner_output)
        STATE["updates"] = STATE.get("updates", 0) + 1
        if STATE["updates"] % 1024 == 0 and len(DYN.reqs) > 64:
            DYN.prune(self.requests)
        n = sum(DYN.chosen.values())
        if LOG_EVERY and n and n % 4096 == 0 and n != STATE.get("dynk_logged"):
            STATE["dynk_logged"] = n
            _log(DYN.summary())
        return out

    cls.make_spec_decoding_stats = make_spec_decoding_stats
    cls.update_from_output = update_from_output
    _log(f"dynamic K v3 on: batch-1 normal steps verify {DYN.lo}, {DYN.mid} or {DYN.hi} drafts "
         f"(initial relative costs {DYN.costs()}, decay {DYN.decay}, n0 {DYN.n0}, "
         f"explore up every {DYN.explore} / down every {DYN.explore_lo}, optimism {DYN.optimism}, "
         f"cost = median of 64){'; W6_DYNK_EARLY: decided in propose(), short Markov loop on K_LO steps' if DYNK_EARLY else ''}"
         f"{'; W6_DYNK_BLOCK5: K_LO steps draft a K_LO block' if DYNK_BLOCK5 else ''}"
         f"{' (W6_BLOCK5_CHECK: full block too, compared)' if BLOCK5_CHECK else ''}")


@register("suffix", "vllm.v1.worker.gpu.states")
def patch_states(module) -> None:
    """A new request in a slot starts in normal mode (no stale copy-mode flag from the slot's previous owner)."""
    cls = module.RequestState
    orig = cls.add_request

    def add_request(self, req_id, *args, **kwargs):
        orig(self, req_id, *args, **kwargs)
        drafter = STATE["drafter"]
        if drafter is not None:
            drafter.lflag_host[self.req_id_to_index[req_id]] = 0

    cls.add_request = add_request
