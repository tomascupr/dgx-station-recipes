#!/usr/bin/env python3
"""Drive build_mix.py requests against Inkling 2 Small to collect expert routing counts."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time
import urllib.request


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mix")
    p.add_argument("log")
    p.add_argument("--base-url", default="http://127.0.0.1:30008")
    p.add_argument("--model", default="inkling-2-small")
    p.add_argument("--conc", type=int, default=16)
    p.add_argument("--limit", type=int, default=400)
    p.add_argument("--max-tokens", type=int, default=512)
    a = p.parse_args()

    lines = open(a.mix).read().splitlines()[1:]
    items = [json.loads(l) for l in (lines[: a.limit] if a.limit else lines)]
    lock = threading.Lock()
    done = [0]

    with open(a.log, "w") as out:
        def one(item: dict) -> dict:
            body = dict(item["body"])
            body["model"] = a.model
            body["max_tokens"] = min(int(body.get("max_tokens", a.max_tokens)), a.max_tokens)
            # Remove model-specific kwargs that Inkling 2 renderer does not use
            body.pop("chat_template_kwargs", None)
            rec = {"kind": item["kind"]}
            t0 = time.time()
            try:
                req = urllib.request.Request(
                    a.base_url.rstrip("/") + "/v1/chat/completions",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                d = json.load(urllib.request.urlopen(req, timeout=600))
                ch = d["choices"][0]
                rec.update(
                    prompt_tokens=d["usage"]["prompt_tokens"],
                    completion_tokens=d["usage"]["completion_tokens"],
                    finish=ch.get("finish_reason"),
                )
            except Exception as exc:
                rec["error"] = f"{type(exc).__name__}: {exc}"[:300]
            rec["s"] = round(time.time() - t0, 1)
            with lock:
                done[0] += 1
                out.write(json.dumps(rec) + "\n")
                out.flush()
                if done[0] % 50 == 0:
                    print(f"progress {done[0]}/{len(items)}", flush=True)
            return rec

        t0 = time.time()
        with ThreadPoolExecutor(a.conc) as ex:
            recs = list(ex.map(one, items))

    print(json.dumps({
        "requests": len(recs),
        "errors": sum("error" in r for r in recs),
        "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in recs),
        "completion_tokens": sum(r.get("completion_tokens", 0) for r in recs),
        "elapsed_s": round(time.time() - t0, 1),
    }))


if __name__ == "__main__":
    main()
