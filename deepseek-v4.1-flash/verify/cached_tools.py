#!/usr/bin/env python3
"""Time cached coding sessions on the local server. Print one JSON record per request.

Trial zero primes each cache. Compare only eligible rows, matching coding runs by
case and seed. The assistant and file reads in the prompt are synthetic.
"""
import argparse
import http.client
import json
import os
import re
import time
import uuid
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
# Each pair is the number of earlier reads and the expected prompt length with this recipe.
CASES = {"warm": (178, 194393), "comparison": (172, 193954), "large": (360, 391728),
         "code": (178, 197014), "large-code": (360, 394349)}
TOOLS = [{"type": "function", "function": {
    "name": f"read_{i}", "description": "Read a file with line numbers.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
}} for i in range(25)]


class BenchmarkError(Exception):
    """Error with a message safe to print without including server responses or local paths."""


def history(case):
    source = (DATA / "coding_source.py").read_text()
    comparisons = "".join(f"def check_{j}(value, limit):\n    return value < limit\n" for j in range(75))
    messages = [{"role": "system", "content": "You are a coding agent."},
                {"role": "user", "content": "Find the bug in the limit checks."}]
    for i in range(1, CASES[case][0] + 1):
        path = f"src/module_{i}.py"
        call = {"id": f"call_{i}", "type": "function", "function": {
            "name": "read_0", "arguments": json.dumps({"path": path})}}
        start = i * 4193 % len(source)
        text = comparisons if case == "comparison" else (source + source)[start:start + 4200]
        messages.extend([
            {"role": "assistant", "reasoning": f"Check module {i}.", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": f"# {path}\n{text}"},
        ])
    return messages


def payload(model, case, prefix, salt, trial):
    if case.endswith("code"):
        prompt = ("Stop reading files. Write the code directly without tool calls.\n"
                  + (DATA / "fixed_prompt.txt").read_text())
        params = dict(tools=TOOLS, tool_choice="auto", cache_salt=salt, reasoning_effort="high",
                      seed=130200 + trial if trial else 0, max_tokens=2048 if trial else 64)
    else:
        prompt = (f"Checkpoint {trial:04}. Stop reading files. Confirm receipt of the source. "
                  "Reply with only READY and no other text. Do not call tools.")
        params = dict(max_tokens=512, tools=TOOLS, tool_choice="auto", reasoning_effort="high", cache_salt=salt)
    body = dict(model=model, stream=True, stream_options={"include_usage": True},
                messages=prefix + [{"role": "user", "content": prompt}], **params)
    return json.dumps(body).encode(), params.get("seed")


def metrics(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", "/metrics")
        res = conn.getresponse()
        if res.status != 200:
            raise BenchmarkError(f"metrics HTTP {res.status}")
        values = {}
        for line in res.read().decode().splitlines():
            if not line.startswith("vllm:") or "{" not in line:
                continue
            name, labels = line[5:].split("{", 1)
            value = float(line.rsplit(" ", 1)[1])
            values[name] = values.get(name, 0) + value
            if name == "spec_decode_num_accepted_tokens_per_pos_total":
                match = re.search(r'(?:^|,)position="([0-9]+)"', labels)
                if match:
                    pos = f"accepted_at_{int(match[1])}"
                    values[pos] = values.get(pos, 0) + value
        return values
    finally:
        conn.close()


def idle(counters):
    return not counters["num_requests_running"] and not counters["num_requests_waiting"]


def wait_idle(port):
    deadline = time.monotonic() + 60
    while not idle(before := metrics(port)):
        if time.monotonic() >= deadline:
            raise BenchmarkError("Server busy for 60 seconds")
        time.sleep(0.3)
    return before


def measure(port, headers, data, case, trial):
    before = wait_idle(port)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=240)
    first = finish = usage = None
    content = []
    start = time.monotonic()
    try:
        conn.request("POST", "/v1/chat/completions", data, headers)
        res = conn.getresponse()
        if res.status != 200:
            raise BenchmarkError(f"completion HTTP {res.status}")
        for line in res:
            if not line.startswith(b"data: {"):
                continue
            packet = json.loads(line[6:])
            if packet.get("usage"):
                usage = packet["usage"]
            if packet.get("choices"):
                choice = packet["choices"][0]
                delta = choice.get("delta") or {}
                fields = ("reasoning", "reasoning_content", "content", "tool_calls")
                if first is None and any(delta.get(k) for k in fields):
                    first = time.monotonic()
                if not case.endswith("code") and delta.get("content"):
                    content.append(delta["content"])
                finish = choice.get("finish_reason") or finish
        end = time.monotonic()
    finally:
        conn.close()
    if first is None or not usage or finish not in ("length", "stop"):
        raise BenchmarkError("Incomplete or unexpected completion stream")
    after = metrics(port)

    def diff(name):
        return after[name] - before[name]

    prompt, out = usage["prompt_tokens"], usage["completion_tokens"]
    clean = (idle(after) and diff("request_success_total") == 1 and diff("prompt_tokens_total") == prompt
             and abs(diff("generation_tokens_total") - out) <= 2)
    wall = end - start
    row = dict(case=case, trial=trial, clean=clean, conc=1, prompt=prompt, out=out, wall=round(wall, 4),
               e2e_tps=round(out / wall, 2), ttft_ms=round(1000 * (first - start), 2), length=int(finish == "length"))
    if out >= 128:
        row["decode_tps"] = round((out - 1) / (end - first), 2)
    if clean:
        steps = diff("spec_decode_num_drafts_total")
        row.update(hits=int(diff("prefix_cache_hits_total")), steps=int(steps),
                   server_ttft_ms=round(1000 * diff("time_to_first_token_seconds_sum"), 2))
        if steps:
            row["tokens_per_step"] = round(1 + diff("spec_decode_num_accepted_tokens_total") / steps, 4)
            if "spec_decode_num_draft_tokens_total" in before:
                row["draft_tokens"] = int(diff("spec_decode_num_draft_tokens_total"))
            positions = sorted(int(k.removeprefix("accepted_at_"))
                               for k in before.keys() & after.keys() if k.startswith("accepted_at_"))
            if positions and positions == list(range(len(positions))):
                row["accepted_by_position"] = [int(diff(f"accepted_at_{i}")) for i in positions]
    if case.endswith("code"):
        complete = out == 2048 and finish == "length"
    else:
        complete = row["correct"] = "".join(content).strip() == "READY" and finish == "stop"
    # Keep the paired benchmark's tolerance of at most 1,014 uncached prompt tokens.
    row["eligible"] = (trial > 0 and clean and complete and prompt == CASES[case][1]
                       and row["hits"] >= prompt - 1014)
    return row


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--cases", nargs="+", choices=list(CASES), default=["warm"])
    cli.add_argument("--rounds", type=int, default=5, help="measured turns per case, excluding warm-up")
    cli.add_argument("--port", type=int, default=os.getenv("DS41_PORT", "30003"))
    cli.add_argument("--model", default=os.getenv("DS41_SERVED", "deepseek-v4.1-flash"))
    home = Path(os.getenv("DS41_HOME", "~/.ds41"))
    cli.add_argument("--key-file", type=Path, default=os.getenv("DS41_API_KEY_FILE", home / "api-key"))
    args = cli.parse_args(argv)
    if args.rounds < 1 or not 1 <= args.port <= 65535:
        cli.error("Use a positive round count and a valid port")
    try:
        key = args.key_file.expanduser().read_text().strip()
        if not key:
            raise BenchmarkError("Empty API key file")
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
        failed = False
        for case in args.cases:
            prefix, salt = history(case), uuid.uuid4().hex
            overlaps = 0
            for trial in range(args.rounds + 1):
                data, seed = payload(args.model, case, prefix, salt, trial)
                while True:
                    row = measure(args.port, headers, data, case, trial)
                    if seed is not None:
                        row["seed"] = seed
                    print(json.dumps(row), flush=True)
                    if row["clean"]:
                        break
                    overlaps += 1
                    if overlaps >= 2:
                        raise BenchmarkError("Two overlapping requests. Retry when the server is idle")
                if trial and not row["eligible"]:
                    failed = True
        if failed:
            raise BenchmarkError("Some measured turns missed the cache, expected prompt length or completion checks")
    except BenchmarkError as exc:
        cli.exit(1, f"{exc}\n")
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, RuntimeError) as exc:
        cli.exit(1, f"{type(exc).__name__} reading fixtures, credentials, local metrics or stream\n")


if __name__ == "__main__":
    main()
