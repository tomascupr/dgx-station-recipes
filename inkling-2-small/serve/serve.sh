#!/usr/bin/env bash
# up | down | status | logs. Never stops ds41 or ds41-sidecar.
# Starts two containers on the DGX Station:
#   1. inkling2-sidecar on the RTX PRO 6000 (CDI device, SM120 cold NVFP4 experts)
#   2. inkling2 on the GB300 (hot TRT-LLM-gen NVFP4 + all MXFP8 + DSpark MTP + Grace Humming UVA)
# If a dsv41 container exists, `up` refuses. Removing it requires owner approval
# and that recipe's own teardown: (cd ../deepseek-v4.1-flash && ./ds41 down).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck disable=SC1091
. "$ROOT/serve/docker.sh"
log() { printf '[inkling2] %s\n' "$*"; }
die() { printf '[inkling2] ERROR: %s\n' "$*" >&2; exit 1; }

gpu_uuid() {
  PYTHONPATH="$ROOT/peer${PYTHONPATH:+:$PYTHONPATH}" \
    python3 -c 'import sys; from gpus import find; print(find(sys.argv[1])["uuid"])' "$1"
}

placement_has_cold() {
  python3 -c '
import json, sys
p = json.load(open(sys.argv[1]))
has_cold = any(row.get("cold") for row in p["layers"].values())
print("1" if has_cold else "0")
' "$1"
}

down() {
  local name state
  for name in inkling2 inkling2-sidecar; do
    state=$(container_state "$name")
    if [ "$state" = present ]; then
      _docker rm -f "$name" >/dev/null
      log "removed $name"
    fi
  done
  rm -f "${INKLING2_SEGMENT:-/dev/shm/inkling2-peer}" 2>/dev/null || true
}

wait_sidecar() {
  local i
  for i in $(seq 1 90); do
    if _docker logs inkling2-sidecar 2>&1 | grep -q "INKLING2_SIDECAR ACTIVE"; then
      return 0
    fi
    if ! _docker ps -q -f name=^inkling2-sidecar$ | grep -q .; then
      _docker logs --tail 30 inkling2-sidecar >&2 || true
      die "inkling2-sidecar exited before becoming ready"
    fi
    sleep 2
  done
  die "inkling2-sidecar did not become ready within 180s"
}

wait_healthy() {
  local url="http://127.0.0.1:${INKLING2_PORT}/health" i
  for i in $(seq 1 240); do
    if curl -sf "$url" >/dev/null 2>&1; then
      return 0
    fi
    if ! _docker ps -q -f name=^inkling2$ | grep -q .; then
      _docker logs --tail 40 inkling2 >&2 || true
      die "inkling2 exited before /health became ready"
    fi
    sleep 3
  done
  die "inkling2 did not become healthy within 720s (first cold compile can take ~6 min)"
}

up() {
  local state
  state=$(container_state ds41)
  if [ "$state" != absent ]; then
    die "ds41 or ds41-sidecar is present. This script will not stop dsv41. Bringing Inkling up needs that container removed, and that needs the owner's approval. After approval: (cd ../deepseek-v4.1-flash && ./ds41 down) && ./inkling2 up"
  fi
  state=$(container_state ds41-sidecar)
  if [ "$state" != absent ]; then
    die "ds41 or ds41-sidecar is present. This script will not stop dsv41. Bringing Inkling up needs that container removed, and that needs the owner's approval. After approval: (cd ../deepseek-v4.1-flash && ./ds41 down) && ./inkling2 up"
  fi

  PYTHONPATH="$ROOT/peer${PYTHONPATH:+:$PYTHONPATH}" python3 "$ROOT/peer/preflight.py"
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi is not installed"
  [ -n "${INKLING2_MODEL_DIR:-}" ] || die "set INKLING2_MODEL_DIR"
  [ -f "$INKLING2_MODEL_DIR/config.json" ] || die "no config.json in $INKLING2_MODEL_DIR"
  [ -f "${INKLING2_PLACEMENT:-}" ] || die "placement not found: ${INKLING2_PLACEMENT:-unset} (run ./inkling2 plan or use routing/placement-mix-v1.json)"

  local gb rtx has_cold cache_dir
  gb=$(gpu_uuid gb300)
  [ -n "$gb" ] || die "no GB300 visible"
  has_cold=$(placement_has_cold "$INKLING2_PLACEMENT")

  cache_dir="${INKLING2_HOME}/cache"
  mkdir -p "$cache_dir/triton" "$cache_dir/flashinfer" "$cache_dir/vllm" "$cache_dir/humming"
  down

  local -a peer_env=(
    -e PYTHONPATH=/w/peer
    -e INKLING2_PEER=1
    -e INKLING2_PLACEMENT=/placement.json
    -e INKLING2_GRACE_OVERLAP="${INKLING2_GRACE_OVERLAP}"
    -e INKLING2_SELFCHECK="${INKLING2_SELFCHECK}"
  )

  if [ "$has_cold" = 1 ]; then
    rtx=$(gpu_uuid rtx)
    [ -n "$rtx" ] || die "placement has cold experts but no RTX PRO 6000 is visible"
    log "starting RTX sidecar on ${rtx} (backend=${INKLING2_RTX_BACKEND})"
    _docker run -d --name inkling2-sidecar \
      --device "nvidia.com/gpu=${rtx}" \
      --ipc host --shm-size 32g --ulimit memlock=-1 --cap-add IPC_LOCK \
      -v "$INKLING2_MODEL_DIR:/model:ro" \
      -v "$ROOT:/w:ro" \
      -v "$INKLING2_PLACEMENT:/placement.json:ro" \
      -v "$cache_dir/triton:/root/.triton" \
      -v "$cache_dir/humming:/root/.cache/humming" \
      --entrypoint python3 \
      "$INKLING2_IMAGE" \
      /w/peer/sidecar.py /model /placement.json "$INKLING2_SEGMENT" \
      --backend "$INKLING2_RTX_BACKEND" >/dev/null
    wait_sidecar
    log "RTX sidecar active on ${INKLING2_SEGMENT}"
    peer_env+=(-e INKLING2_CHANNEL="$INKLING2_SEGMENT")
  else
    log "placement has 0 cold experts; skipping RTX sidecar (GB300 + Grace mode)"
  fi

  local -a vllm_args=(
    vllm serve /model
    --served-model-name "$INKLING2_SERVED_NAME"
    --host "$INKLING2_HOST"
    --port "$INKLING2_PORT"
    --gpu-memory-utilization "$INKLING2_GPU_UTIL"
    --max-model-len "$INKLING2_MAX_MODEL_LEN"
    --max-num-seqs "$INKLING2_MAX_NUM_SEQS"
    --max-num-batched-tokens "$INKLING2_MAX_NUM_BATCHED_TOKENS"
    --enable-prefix-caching
    --compilation-config "{\"decode_cudagraph_capture_request_sizes\":${INKLING2_DECODE_GRAPH_REQS},\"prefill_cudagraph_capture_token_sizes\":${INKLING2_PREFILL_GRAPH_TOKENS}}"
    --enable-auto-tool-choice
    --tool-call-parser inkling
    --reasoning-parser inkling
  )
  if [ "${INKLING2_DSPARK_TOKENS:-0}" -gt 0 ]; then
    vllm_args+=(--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":${INKLING2_DSPARK_TOKENS}}")
  fi
  if [ -n "${INKLING2_API_KEY_FILE:-}" ] && [ -s "$INKLING2_API_KEY_FILE" ]; then
    vllm_args+=(--api-key "$(tr -d '\r\n' < "$INKLING2_API_KEY_FILE")")
  fi

  log "starting GB300 vLLM on ${gb} (util=${INKLING2_GPU_UTIL}, maxlen=${INKLING2_MAX_MODEL_LEN}, dspark=${INKLING2_DSPARK_TOKENS})"
  _docker run -d --name inkling2 \
    --gpus "device=${gb}" \
    --ipc host --shm-size 32g --network host \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    --cap-add IPC_LOCK --cap-add SYS_NICE \
    -v "$INKLING2_MODEL_DIR:/model:ro" \
    -v "$ROOT:/w:ro" \
    -v "$INKLING2_PLACEMENT:/placement.json:ro" \
    -v "$cache_dir/triton:/root/.triton" \
    -v "$cache_dir/flashinfer:/root/.cache/flashinfer" \
    -v "$cache_dir/vllm:/root/.cache/vllm" \
    -v "$cache_dir/humming:/root/.cache/humming" \
    "${peer_env[@]}" \
    -e HF_HUB_OFFLINE=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=pinned_max_cached_size_mb:1024 \
    --entrypoint numactl \
    "$INKLING2_IMAGE" \
    --membind=0 \
    "${vllm_args[@]}" >/dev/null

  wait_healthy
  log "ready: http://${INKLING2_HOST}:${INKLING2_PORT}/v1 (model ${INKLING2_SERVED_NAME})"
}

status() {
  local a b name st
  a=$(container_state ds41)
  b=$(container_state ds41-sidecar)
  if [ "$a" = present ] || [ "$b" = present ]; then
    log "dsv41 containers are present. ./inkling2 up will refuse."
  else
    log "dsv41 containers are not present."
  fi
  for name in inkling2-sidecar inkling2; do
    st=$(container_state "$name")
    if [ "$st" = present ]; then
      _docker ps -a --filter "name=^${name}$" --format '{{.Names}} {{.Status}}'
    else
      log "$name container is not present."
    fi
  done
}

logs() {
  _docker logs -f "${1:-inkling2}"
}

case "${1:-}" in
  up) up ;;
  down) down ;;
  status) status ;;
  logs) shift; logs "$@" ;;
  *) die "usage: serve.sh up|down|status|logs [inkling2|inkling2-sidecar]" ;;
esac
