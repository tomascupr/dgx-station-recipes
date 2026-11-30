#!/usr/bin/env python3
"""One chat with a tool definition must come back as a parsed tool call."""
import argparse, json, urllib.request
from pathlib import Path


def _headers(key_file: str) -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if key_file:
        p = Path(key_file).expanduser()
        if p.is_file():
            key = p.read_text().strip()
            if key:
                h["Authorization"] = f"Bearer {key}"
    return h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:30008")
    p.add_argument("--key-file", default="")
    p.add_argument("--model", default="inkling-2-small")
    a = p.parse_args()
    hdrs = _headers(a.key_file)
    weather = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    body = {
        "model": a.model,
        "max_tokens": 4096,
        "tools": [weather],
        "tool_choice": "auto",
        "messages": [{"role": "user", "content": "What's the weather in Denver right now? Use the tool."}],
    }
    req = urllib.request.Request(
        a.base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers=hdrs,
    )
    out = json.load(urllib.request.urlopen(req, timeout=600))
    calls = out["choices"][0]["message"].get("tool_calls") or []
    ok = any(c["function"]["name"] == "get_weather" and "denver" in c["function"]["arguments"].lower() for c in calls)
    print("tool call", "PASS" if ok else "FAIL", [(c["function"]["name"], c["function"]["arguments"]) for c in calls])
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
