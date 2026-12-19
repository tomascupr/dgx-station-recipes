"""Verify first-delta equivalence in the 0.31.0 image with the actual checkpoint tokenizer, CPU only."""
import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import tokenizers
from transformers import TokenizersBackend
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest, detokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fastpath"))
import fastpath_ds41_api as api  # noqa: E402


def request(ids, skip=True, spaces=True, stop=None, include=False):
    params = SamplingParams(skip_special_tokens=skip, spaces_between_special_tokens=spaces,
                            stop=stop, include_stop_str_in_output=include, max_tokens=1024)
    return EngineCoreRequest(request_id="prefix", prompt_token_ids=ids, mm_features=None,
                             sampling_params=params, pooling_params=None, arrival_time=0,
                             lora_request=None, cache_salt=None, data_parallel_rank=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer_file")
    parser.add_argument("--repeats", type=int, default=13)
    args = parser.parse_args()
    tokenizer = TokenizersBackend(tokenizer_file=args.tokenizer_file)
    backend = tokenizer._tokenizer
    print("backend", tokenizers.__version__, type(backend), type(backend.decoder), flush=True)
    fast = detokenizer.FastIncrementalDetokenizer
    baseline_init = fast.__init__
    api.patch_detokenizer(detokenizer)
    rng = random.Random(121419)
    markers = (api.THINK_START_ID, api.THINK_END_ID)

    def build(req, original):
        if original:
            # Keep the same stop-string logic on both arms.
            decoder = fast.__new__(fast)
            baseline_init(decoder, tokenizer, req)
            return decoder
        decoder = detokenizer.IncrementalDetokenizer.from_new_request(tokenizer, req)
        assert isinstance(decoder, fast)
        return decoder

    def compare(req, chunks, shorten):
        saved = list(req.prompt_token_ids)
        child = api._stream_request(tokenizers, tokenizer, req)
        assert (child is not req) == shorten
        if shorten:
            assert child.prompt_token_ids == saved[-1:]
        a, b = build(req, True), build(req, False)
        for i, block in enumerate(chunks):
            stop_a, stop_b = a.update(list(block), False), b.update(list(block), False)
            assert stop_a == stop_b and a.output_text == b.output_text
            done = stop_a is not None or i == len(chunks) - 1
            for delta in (False, True):
                assert a.get_next_output_text(done, delta) == b.get_next_output_text(done, delta)
            assert a.output_token_ids == b.output_token_ids
            if done:
                break
        assert req.prompt_token_ids == saved

    def encode(text):
        return backend.encode(text, add_special_tokens=False).ids

    ids = encode("Verze 3 • 中文 👩🏽‍💻\n" * 80)
    text = encode("Český text 🦊 漢字 <｜DSML｜ calls>\nend </think> code end here")
    count = 0
    for marker in markers:
        for skip in (True, False):
            for spaces in (True, False):
                for include in (True, False):
                    for width in (1, 5, 32):
                        compare(request(ids + [marker], skip, spaces, ["end"], include),
                                [text[i:i + width] for i in range(0, len(text), width)], True)
                        count += 1
        for _ in range(256):
            # Random vocabulary IDs can end and begin with incomplete UTF-8 bytes.
            vocab = backend.get_vocab_size()
            prefix = rng.choices(range(vocab), k=600) + [marker]
            blocks = [[rng.randrange(vocab)] for _ in range(9)] + [text]
            compare(request(prefix, rng.choice([True, False]), rng.choice([True, False])), blocks, True)
            count += 1
    for prompt in [ids + [123], [markers[0]], [], ids[:510] + [markers[0]]]:
        compare(request(prompt), [text], False)
    compare(request(ids[:511] + [markers[0]]), [text], True)
    # A special marker hidden by the tokenizer would allow a UTF-8 character to span the boundary.
    config = json.loads(backend.to_str())
    for added in config["added_tokens"]:
        if added["id"] in markers:
            added["special"] = True
    hidden = SimpleNamespace(_tokenizer=tokenizers.Tokenizer.from_str(json.dumps(config)))
    for marker in markers:
        req = request(ids + [marker])
        assert api._stream_request(tokenizers, hidden, req) is req
        visible = request(ids + [marker], skip=False)
        assert api._stream_request(tokenizers, hidden, visible).prompt_token_ids == [marker]
    original = backend.decoder
    backend.decoder = tokenizers.decoders.WordPiece()
    req = request(ids + [markers[0]])
    assert api._stream_request(tokenizers, tokenizer, req) is req
    backend.decoder = original
    print(f"PASS {count} paired streams, fallback checks, input IDs preserved", flush=True)

    source = (Path(__file__).parent / "data/coding_source.py").read_text()
    base = encode(source)
    long_ids = (base * (194391 // len(base) + 1))[:194391] + [128804, markers[0]]
    req = request(long_ids)
    pair = [True, False]
    samples = {original: [] for original in pair}
    for i in range(args.repeats + 1):
        rng.shuffle(pair)
        out = []
        for original in pair:
            start = time.perf_counter()
            decoder = build(req, original)
            decoder.update([text[0]], False)
            out.append(decoder.get_next_output_text(False, True))
            elapsed = (time.perf_counter() - start) * 1000
            if i:
                samples[original].append(elapsed)
        assert out[0] == out[1] and req.prompt_token_ids == long_ids
    if args.repeats:
        print(f"CPU init and first token, n={args.repeats}, prompt={len(long_ids)}, "
              f"full={statistics.median(samples[True]):.4f} ms, "
              f"marker={statistics.median(samples[False]):.4f} ms")


if __name__ == "__main__":
    main()
