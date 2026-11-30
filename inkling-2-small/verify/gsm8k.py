#!/usr/bin/env python3
"""GSM8K-200: effort high, T=0.3, 16 concurrent, score the final number."""
import argparse, json, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
HERE = Path(__file__).resolve().parent


def _headers(key_file: str) -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if key_file:
        p = Path(key_file).expanduser()
        if p.is_file():
            key = p.read_text().strip()
            if key:
                h["Authorization"] = f"Bearer {key}"
    return h


def norm(s: str) -> str:
    s = s.replace(",", "").rstrip(".")
    try:
        v = float(s)
        return str(int(v)) if v == int(v) else str(v)
    except ValueError:
        return s


def pred(text: str) -> str:
    text = text or ""
    m = re.search(r"####\s*(.*)", text)
    seg = m.group(1) if m else (re.findall(r"\\boxed\{([^}]*)\}", text) or [text])[-1]
    nums = NUM.findall(seg.replace("$", ""))
    return norm(nums[0] if m and nums else (nums[-1] if nums else ""))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:30008")
    p.add_argument("--key-file", default="")
    p.add_argument("--model", default="inkling-2-small")
    p.add_argument("--effort", default="high")
    p.add_argument("--conc", type=int, default=16)
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--min-acc", type=float, default=95.0)
    p.add_argument("--out", default="/tmp/inkling2-gsm8k-200.jsonl")
    a = p.parse_args()
    hdrs = _headers(a.key_file)
    rows = [json.loads(l) for l in open(HERE / "data/gsm8k-200.jsonl")][: a.limit]

    def ask(i: int):
        r = rows[i]
        gold = norm(r["answer"].split("####")[-1].strip())
        body = {
            "model": a.model,
            "temperature": 0.3,
            "max_tokens": 16384,
            "chat_template_kwargs": {"reasoning_effort": a.effort},
            "messages": [
                {
                    "role": "user",
                    "content": r["question"]
                    + "\n\nSolve the problem. End your reply with a final line of the form '#### <number>'.",
                }
            ],
        }
        t = time.time()
        try:
            req = urllib.request.Request(
                a.base_url.rstrip("/") + "/v1/chat/completions",
                data=json.dumps(body).encode(),
                headers=hdrs,
            )
            d = json.loads(urllib.request.urlopen(req, timeout=1800).read())
            ch = d["choices"][0]
            content = ch["message"].get("content") or ""
            pr = pred(content)
            return dict(
                i=i,
                gold=gold,
                pred=pr,
                ok=pr == gold,
                finish=ch.get("finish_reason"),
                ctoks=d["usage"]["completion_tokens"],
                sec=round(time.time() - t, 1),
                tail=content[-200:],
            )
        except Exception as e:
            return dict(
                i=i,
                gold=gold,
                pred=None,
                ok=False,
                finish="error",
                error=str(e)[:300],
                sec=round(time.time() - t, 1),
            )

    t0 = time.time()
    with ThreadPoolExecutor(a.conc) as ex, open(a.out, "w") as f:
        res = []
        for r in ex.map(ask, range(len(rows))):
            res.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
    ok = sum(r["ok"] for r in res)
    runaways = sum(r["finish"] == "length" for r in res)
    errors = sum(r["finish"] == "error" for r in res)
    acc = 100 * ok / len(res)
    print(
        json.dumps(
            dict(
                n=len(res),
                correct=ok,
                acc=round(acc, 2),
                runaways=runaways,
                errors=errors,
                wall_s=round(time.time() - t0),
                median_ctoks=sorted(r.get("ctoks", 0) for r in res)[len(res) // 2],
            )
        )
    )
    raise SystemExit(0 if acc >= a.min_acc else 1)


if __name__ == "__main__":
    main()
