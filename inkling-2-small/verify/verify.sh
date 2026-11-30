#!/usr/bin/env bash
# End-to-end verification suite against a running Inkling 2 Small server.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BASE="http://127.0.0.1:${INKLING2_PORT:-30008}"
MODEL="${INKLING2_SERVED_NAME:-inkling-2-small}"
KEY_FILE="${INKLING2_API_KEY_FILE:-}"
QUICK=0
for arg in "$@"; do
  case "$arg" in
    --quick) QUICK=1 ;;
    *) printf 'usage: verify.sh [--quick]\n' >&2; exit 2 ;;
  esac
done

KEY_ARGS=()
if [ -n "$KEY_FILE" ] && [ -s "$KEY_FILE" ]; then
  KEY_ARGS=(--key-file "$KEY_FILE")
fi

curl -sf "$BASE/health" >/dev/null || { echo "Server not healthy at $BASE/health" >&2; exit 1; }
python3 "$ROOT/verify/tool.py" --base-url "$BASE" --model "$MODEL" "${KEY_ARGS[@]}"
python3 "$ROOT/verify/coding.py" --base-url "$BASE" --model "$MODEL" "${KEY_ARGS[@]}" --runs 3
if [ "$QUICK" = 1 ]; then
  python3 "$ROOT/verify/decode.py" --base-url "$BASE" --model "$MODEL" "${KEY_ARGS[@]}" --conc 1,16 --window 20 --warmup 10
  exit 0
fi
python3 "$ROOT/verify/decode.py" --base-url "$BASE" --model "$MODEL" "${KEY_ARGS[@]}" --conc 1,4,8,16,32 --window 30 --warmup 10
python3 "$ROOT/verify/gsm8k.py" --base-url "$BASE" --model "$MODEL" "${KEY_ARGS[@]}" --conc 16
python3 "$ROOT/verify/needle.py" --base-url "$BASE" --model "$MODEL" "${KEY_ARGS[@]}" --tokens 200000 --depths 0.1,0.5,0.9
