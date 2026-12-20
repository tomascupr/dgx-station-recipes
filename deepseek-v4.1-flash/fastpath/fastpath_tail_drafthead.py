"""tail_drafthead_*: the DSpark drafter's base logits from a quantized full-vocabulary copy of the LM head (W5).

The target keeps its BF16 LM head. The drafter builds its own full-vocabulary copy before
KV-cache profiling. Only DSparkDeepseekV4ForCausalLM.compute_draft_logits changes. The
Markov sampler and its verification cache use the same draft logits.

The component name tail_drafthead_mxfp8 is historical. FMT selects the weight format.
This recipe uses MXFP4 weights with two-term MXFP8 activations in w5_dghead.
The boot log prints the active format and memory use.
"""
from __future__ import annotations

import sys

try:
    from fastpath_hook import register
except ImportError:  # imported directly by tests
    def register(component, target):
        return lambda fn: fn

SPECULATOR_MODULE = "vllm.v1.worker.gpu.spec_decode.dspark.speculator"
NAME = "tail_drafthead_mxfp8"
FMT = "mxfp4"
TWO_TERM = True


def install_head(spec, model):
    """Build the quantized head for `model` (a loaded full-vocab DSpark drafter) and route compute_draft_logits to it.
    Raises when the drafter has a reduced vocabulary: the shipped recipe requires the full-vocab head."""
    import types

    from w5_dghead import DGHead

    if getattr(model, "draft_id_to_target_id", None) is not None:
        raise RuntimeError(f"{NAME}: drafter has a reduced vocabulary; the shipped recipe requires full-vocab")
    head = DGHead(model.lm_head.weight, FMT, two_term=TWO_TERM)
    max_m = int(spec.max_num_reqs) * int(spec.num_speculative_steps)
    head.warmup(max_m)  # DeepGEMM JIT for every draft width, here and never inside a graph capture

    def compute_draft_logits(m, hidden_states):
        return head(m.model.norm(hidden_states))

    model._w5_head = head
    model.compute_draft_logits = types.MethodType(compute_draft_logits, model)
    sys.stderr.write(f"DS41_FASTPATH {NAME}: draft head {FMT} x MXFP8 2-term activations "
                     f"(DeepGEMM), extra HBM {head.nbytes:,} B (allocated in load_draft_model), warmed M=1..{max_m}\n")
    return head


def patch(module) -> None:
    cls = module.DSparkSpeculator
    if getattr(cls, "_w5_drafthead", None) is not None:
        raise RuntimeError(f"{NAME}: {cls._w5_drafthead} is already installed; install one tail_drafthead_* component")
    orig_load = cls.load_draft_model

    def load_draft_model(self, target_model, target_attn_layer_names):
        model = orig_load(self, target_model, target_attn_layer_names)
        install_head(self, model)
        return model

    cls.load_draft_model = load_draft_model
    cls._w5_drafthead = NAME


patch = register(NAME, SPECULATOR_MODULE)(patch)
