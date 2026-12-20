#!/usr/bin/env python3
"""Offline check of the mounted 1017 prompt renderer against its original flat spelling matcher.

uv run --with tokenizers==0.23.2 verify/tokenizer_warm.py /path/to/tokenizer.json
"""
import argparse
import copy
import importlib
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import tokenizers


def load_overlay():
    """Use the checkout's actual wrapper and encoding, without loading vLLM or a GPU driver."""
    pkg = ModuleType("probe")
    pkg.__path__ = [str(Path(__file__).resolve().parents[1] / "docker/overlay-1017/vllm/tokenizers")]
    with patch.dict(sys.modules, {
        "probe": pkg,
        "probe.hf": SimpleNamespace(HfTokenizer=object, get_cached_tokenizer=None),
        "probe.protocol": SimpleNamespace(TokenizerLike=object),
        "transformers": SimpleNamespace(BatchEncoding=dict, TokenizersBackend=object),
        "vllm.entrypoints.chat_utils": SimpleNamespace(ChatCompletionMessageParam=dict),
    }):
        return importlib.import_module("probe.deepseek_v41")


class Backend:
    """The HF methods used by the overlay, backed by the checkpoint's real tokenizers BPE."""

    truncation_side = "right"

    def __init__(self, path):
        self.backend_tokenizer = tokenizers.Tokenizer.from_file(str(path))

    def get_added_vocab(self):
        return {token.content: i for i, token in self.backend_tokenizer.get_added_tokens_decoder().items()}

    def encode(self, text, add_special_tokens=False):
        return self.backend_tokenizer.encode(text, add_special_tokens=add_special_tokens).ids


def original_pattern(tokens):
    return "|".join(map(re.escape, sorted(tokens, key=len, reverse=True)))


def tools(count):
    return [{"type": "function", "function": {
        "name": f"read_{i}", "description": "Read a file with line numbers.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    }} for i in range(count)]


def turn(i, result):
    call = {"id": f"call_{i}", "type": "function", "function": {
        "name": "read_0", "arguments": json.dumps({"path": f"src/module_{i}.py"})}}
    return [{"role": "assistant", "reasoning_content": f"Check module {i}.", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": result}]


def render(wrapper, messages, schema):
    start = time.perf_counter()
    text = wrapper.apply_chat_template(messages, tools=schema, tokenize=False, reasoning_effort="high")
    middle = time.perf_counter()
    batch = wrapper(text, add_special_tokens=False, truncation=True, max_length=524288)
    end = time.perf_counter()
    return (text, batch), ((middle - start) * 1000, (end - middle) * 1000, (end - start) * 1000)


def check(overlay, baseline, candidate):
    vocab = list(candidate.get_added_vocab())
    # Include overlapping prefixes, short spellings and regex metacharacters even when the checkpoint has none.
    literals = vocab + ["<", "<a", "<ab", "<abc", "<abc>", "a(", "a(b)", ".*", ".*?", "x|y"]
    old = re.compile("(" + original_pattern(literals) + ")")
    new = re.compile("(" + overlay._added_token_pattern(literals) + ")")
    rng = random.Random(147)
    parts = ["漢字", "čeština", "🚀", "\ue000", "\r\n", "e\u0301", "<｜Use", "r｜>", "</thi", "nk>"]
    for text in [" ".join(literals), "".join(reversed(literals)), "".join(parts)] + [
        "".join(rng.choices(literals + parts, k=25)) for _ in range(100)
    ]:
        assert old.split(text) == new.split(text), "added-token boundaries changed"
    weird = " ".join(parts + ["<｜User｜>", "<｜ref｜>", "</think>", "｜DSML｜"])
    schema = tools(2)
    schema[0]["function"]["description"] = weird
    history = [{"role": "system", "content": weird}, {"role": "user", "content": [
        {"type": "text", "text": "<｜Use"}, {"type": "text", "text": "r｜>"}]}]
    original = copy.deepcopy(history)
    for i, content in enumerate([weird, "".join(vocab), "x < y && y > 0", "次の行\n🙂"]):
        assistant, result = turn(i, content)
        assistant["reasoning_content"] = assistant["content"] = weird
        args = json.dumps({"path": weird}).replace("<", "\\u003c")
        assistant["tool_calls"][0]["function"]["arguments"] = args if i % 2 else json.dumps(args)
        history.extend([assistant, result])
        before = copy.deepcopy(history)
        ref, _ = render(baseline, history, schema)
        got, _ = render(candidate, history, schema)
        assert ref == got, "rendered bytes, attention mask or token IDs changed"
        ids = candidate.apply_chat_template(history, tools=schema, reasoning_effort="high")
        assert ids == ref[1]["input_ids"] == candidate.encode(got[0], add_special_tokens=False)
        assert history == before and history[:2] == original, "renderer mutated its inputs"
    print(f"PASS {len(vocab):,} checkpoint spellings, overlaps, Unicode, split markers and assistant/tool turns")


def benchmark(baseline, candidate, repeats, case):
    schema = tools(25)
    history = [{"role": "system", "content": "You are a coding agent."},
               {"role": "user", "content": "Find the bug in the limit checks."}]
    fixture = (Path(__file__).parent / "data/coding_source.py").read_text()
    for i in range(1, 501):
        if case == "fixture":
            start = i * 4193 % len(fixture)
            source = (fixture + fixture)[start:start + 4200]
        else:
            source = "".join(f"def check_{j}(value, limit):\n    return value {case} limit\n" for j in range(75))
        history.extend(turn(i, f"# src/module_{i}.py\n" + source))
        if len(candidate.apply_chat_template(history, tools=schema)) >= 193_500:
            break
    else:
        raise AssertionError("failed to build a 194k-token history")
    # Both arms have a hot prefix. Each timed request appends a previously unseen tool call and result.
    assert render(baseline, history, schema)[0] == render(candidate, history, schema)[0]
    samples = [[], []]
    for i in range(repeats):
        nxt = history + turn(10000 + i, f"Line {i}: check_boundary(value, limit) returned False.")
        results = []
        for arm in (i % 2, 1 - i % 2):
            output, timing = render((baseline, candidate)[arm], nxt, schema)
            samples[arm].append(timing)
            results.append(output)
        assert results[0] == results[1], "long-session prompt, IDs or mask changed"
    print(f"PASS {len(results[0][1]['input_ids']):,} tokens, {len(nxt)} messages, '{case}' source, {repeats} pairs")
    for name, arm in zip(("flat", "grouped"), samples):
        template, tokenize, total = map(statistics.median, zip(*arm))
        print(f"  {name:7} median render {template:.2f} ms, tokenize {tokenize:.2f} ms, total {total:.2f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--repeats", type=int, default=9, help="timed pairs per case, 0 for parity only")
    args = parser.parse_args()
    if args.repeats < 0:
        parser.error("--repeats must be nonnegative")
    print(f"tokenizers {tokenizers.__version__}, Python {sys.version.split()[0]}, offline CPU only")
    overlay = load_overlay()
    backend = Backend(args.tokenizer)
    # Both regexes are compiled at construction and then retained by the wrapper's closure.
    with patch.object(overlay, "_added_token_pattern", original_pattern):
        baseline = overlay.get_deepseek_v41_tokenizer(backend)
    candidate = overlay.get_deepseek_v41_tokenizer(backend)
    check(overlay, baseline, candidate)
    if args.repeats:
        for case in ("fixture", "<", ">"):
            benchmark(baseline, candidate, args.repeats, case)


if __name__ == "__main__":
    main()
