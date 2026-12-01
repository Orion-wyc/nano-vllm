#!/usr/bin/env bash
# Verify a real 2-device A3 Regular deployment: two workers + nanorouter.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${NANO_VLLM_MODEL:-/home/developer/models/models/Qwen--Qwen3.5-0.8B/snapshots/master}"
PY="$ROOT/.venv/bin/python"
ROUTER="$ROOT/.npu-bin/nanorouter"
WORKER_A=18101
WORKER_B=18102
ROUTER_PORT=18080

TMP="$(mktemp -d)"
PIDS=()
cleanup() {
  status=$?
  if (( status != 0 )); then
    echo "=== router.log ===" >&2; tail -120 "$TMP/router.log" >&2 || true
    echo "=== worker0.log ===" >&2; tail -120 "$TMP/worker0.log" >&2 || true
    echo "=== worker1.log ===" >&2; tail -120 "$TMP/worker1.log" >&2 || true
    echo "=== master.log ===" >&2; tail -40 "$TMP/master.log" >&2 || true
  fi
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  for pid in "${PIDS[@]:-}"; do
    wait "$pid" 2>/dev/null || true
  done
  mkdir -p /tmp/nano-2p-last
  cp "$TMP"/*.log /tmp/nano-2p-last/ 2>/dev/null || true
  rm -rf "$TMP"
}
trap cleanup EXIT

free_port() {
  "$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'
}

wait_http() {
  local url="$1" timeout="${2:-300}" start
  start=$(date +%s)
  while true; do
    if curl -fsS "$url" >/dev/null 2>&1; then return 0; fi
    if (( $(date +%s) - start > timeout )); then
      echo "timeout waiting for $url" >&2
      return 1
    fi
    sleep 1
  done
}

if [[ ! -d "$MODEL" ]]; then
  echo "model not found: $MODEL" >&2
  exit 1
fi
if [[ ! -x "$ROUTER" ]]; then
  echo "nanorouter binary not found: $ROUTER" >&2
  exit 1
fi

RPC_PORT=$(free_port)
METRICS_PORT=$(free_port)
cat > "$TMP/mooncake.json" <<JSON
{
  "local_hostname": "127.0.0.1",
  "metadata_server": "P2PHANDSHAKE",
  "global_segment_size": "256MB",
  "local_buffer_size": "32MB",
  "protocol": "tcp",
  "device_name": "",
  "master_server_address": "127.0.0.1:$RPC_PORT",
  "tenant_id": "default"
}
JSON

echo "== start mooncake master =="
"$ROOT/.venv/bin/mooncake_master" \
  --rpc_port="$RPC_PORT" --metrics_port="$METRICS_PORT" --logtostderr=false \
  > "$TMP/master.log" 2>&1 &
PIDS+=($!)

echo "== start worker 0 on device 0 =="
"$PY" scripts/run_internal_worker.py \
  --model "$MODEL" --host 127.0.0.1 --port "$WORKER_A" \
  --role regular --device-id 0 --worker-id regular-0 \
  --max-num-seqs 1 --max-model-len 512 --max-num-batched-tokens 512 \
  --gpu-memory-utilization 0.35 --enforce-eager \
  > "$TMP/worker0.log" 2>&1 &
PIDS+=($!)

echo "== start worker 1 on device 1 =="
"$PY" scripts/run_internal_worker.py \
  --model "$MODEL" --host 127.0.0.1 --port "$WORKER_B" \
  --role regular --device-id 1 --worker-id regular-1 \
  --max-num-seqs 1 --max-model-len 512 --max-num-batched-tokens 512 \
  --gpu-memory-utilization 0.35 --enforce-eager \
  > "$TMP/worker1.log" 2>&1 &
PIDS+=($!)

echo "== wait for workers =="
wait_http "http://127.0.0.1:$WORKER_A/internal/info" 300 || { tail -80 "$TMP/worker0.log"; exit 1; }
wait_http "http://127.0.0.1:$WORKER_B/internal/info" 300 || { tail -80 "$TMP/worker1.log"; exit 1; }

echo "== start nanorouter =="
env \
  NANO_ROUTER_LISTEN="127.0.0.1:$ROUTER_PORT" \
  NANO_ROUTER_MODE=regular \
  NANO_ROUTER_MODEL="$MODEL" \
  NANO_ROUTER_WORKERS="regular=http://127.0.0.1:$WORKER_A,regular=http://127.0.0.1:$WORKER_B" \
  NANO_ROUTER_TOKENIZER="$MODEL" \
  NANO_ROUTER_POLICY=round_robin \
  NANO_ROUTER_REQUEST_TIMEOUT_MS=300000 \
  MOONCAKE_CONFIG_PATH="$TMP/mooncake.json" \
  MOONCAKE_STORE_LIBRARY="$ROOT/.venv/lib/python3.12/site-packages/mooncake/libmooncake_store.so" \
  "$ROUTER" > "$TMP/router.log" 2>&1 &
PIDS+=($!)

wait_http "http://127.0.0.1:$ROUTER_PORT/health" 120 || { tail -80 "$TMP/router.log"; exit 1; }

echo "== completion =="
cat > "$TMP/completion_request.json" <<JSON
{"model":"$MODEL","prompt":"Hello","max_tokens":8,"temperature":0}
JSON
set +e
HTTP_CODE=$(curl -sS -o "$TMP/completion.json" -w '%{http_code}' \
  "http://127.0.0.1:$ROUTER_PORT/v1/completions" \
  -H 'Content-Type: application/json' \
  -d @"$TMP/completion_request.json")
CURL_STATUS=$?
set -e
echo "curl_status=$CURL_STATUS http_code=$HTTP_CODE"
cat "$TMP/completion.json" || true
if (( CURL_STATUS != 0 )) || [[ "$HTTP_CODE" != 2* ]]; then
  exit 1
fi
"$PY" - "$TMP/completion.json" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1]))
choices = payload.get("choices") or []
assert choices, payload
print("completion_text", repr(choices[0].get("text")))
print("finish_reason", choices[0].get("finish_reason"))
print("usage", payload.get("usage"))
PY

echo "== chat completion (stream) =="
cat > "$TMP/chat_request.json" <<JSON
{"model":"$MODEL","messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"temperature":0,"stream":true}
JSON
CHAT=$(curl -sS "http://127.0.0.1:$ROUTER_PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d @"$TMP/chat_request.json")
printf '%s\n' "$CHAT" | tail -5
if printf '%s' "$CHAT" | grep -q '"error"'; then
  echo "chat completion returned an error" >&2
  exit 1
fi

echo "2P REGULAR CHECKS PASSED"
