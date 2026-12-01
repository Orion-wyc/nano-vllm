#!/usr/bin/env bash
# Verify the real Mooncake KV pool on 2P A3.
#
# A prefill worker with pooling enabled writes complete blocks and the final
# state snapshot to the classic Mooncake Store. The same prompt is then sent a
# second time through nanorouter; the router's native prefix query must find
# the keys and the prefill worker must load them instead of recomputing them.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${NANO_VLLM_MODEL:-/home/developer/models/models/Qwen--Qwen3.5-0.8B/snapshots/master}"
PY="$ROOT/.venv/bin/python"
ROUTER="$ROOT/.npu-bin/nanorouter"
LIB="$ROOT/.venv/lib/python3.12/site-packages/mooncake/libmooncake_store.so"
PREFILL_PORT=18301
DECODE_PORT=18302
ROUTER_PORT=18082

TMP="$(mktemp -d)"
PIDS=()
cleanup() {
  status=$?
  if (( status != 0 )); then
    echo "=== router.log ===" >&2; tail -160 "$TMP/router.log" >&2 || true
    echo "=== prefill.log ===" >&2; tail -240 "$TMP/prefill.log" >&2 || true
    echo "=== decode.log ===" >&2; tail -160 "$TMP/decode.log" >&2 || true
    echo "=== master.log ===" >&2; tail -40 "$TMP/master.log" >&2 || true
  fi
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  for pid in "${PIDS[@]:-}"; do
    wait "$pid" 2>/dev/null || true
  done
  mkdir -p /tmp/nano-2p-pool-last
  cp "$TMP"/*.log "$TMP"/*.json /tmp/nano-2p-pool-last/ 2>/dev/null || true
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

wait_worker() {
  local name="$1" url="$2" log="$3" pid="$4" timeout="${5:-180}" start
  start=$(date +%s)
  while true; do
    if curl -fsS "$url" >/dev/null 2>&1; then return 0; fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "$name worker exited before becoming ready" >&2
      tail -160 "$log" >&2 || true
      return 1
    fi
    if (( $(date +%s) - start > timeout )); then
      echo "timeout waiting for $name worker at $url" >&2
      tail -160 "$log" >&2 || true
      return 1
    fi
    sleep 1
  done
}

wait_log() {
  local log="$1" pattern="$2" timeout="${3:-120}" start
  start=$(date +%s)
  while true; do
    if grep -q "$pattern" "$log"; then return 0; fi
    if (( $(date +%s) - start > timeout )); then
      echo "timeout waiting for log marker: $pattern" >&2
      tail -160 "$log" >&2 || true
      return 1
    fi
    sleep 1
  done
}

write_config() {
  local path="$1" hostname="$2" protocol="${3:-tcp}"
  cat > "$path" <<JSON
{
  "local_hostname": "$hostname",
  "metadata_server": "P2PHANDSHAKE",
  "global_segment_size": "1GB",
  "local_buffer_size": "64MB",
  "protocol": "$protocol",
  "device_name": "",
  "master_server_address": "127.0.0.1:$RPC_PORT",
  "tenant_id": "default"
}
JSON
}

if [[ ! -d "$MODEL" ]]; then
  echo "model not found: $MODEL" >&2
  exit 1
fi
if [[ ! -x "$ROUTER" ]]; then
  echo "nanorouter binary not found: $ROUTER" >&2
  exit 1
fi
if [[ ! -f "$LIB" ]]; then
  echo "mooncake store library not found: $LIB" >&2
  exit 1
fi

RPC_PORT=$(free_port)
METRICS_PORT=$(free_port)
write_config "$TMP/mooncake-router.json" "127.0.0.1" "tcp"
write_config "$TMP/mooncake-prefill.json" "127.0.0.2" "${NANO_TE_PROTOCOL:-ascend}"
write_config "$TMP/mooncake-decode.json" "127.0.0.3" "${NANO_TE_PROTOCOL:-ascend}"

cat > "$TMP/kv-prefill.json" <<'JSON'
{
  "kv_connector": "NanoMooncakeStoreConnector",
  "kv_role": "kv_producer",
  "kv_connector_extra_config": {
    "pool": {
      "enabled": true,
      "ttl_s": 600,
      "replica_num": 1,
      "max_batch_keys": 256,
      "register_alignment": 2097152
    },
    "transfer": {"notify_timeout_s": 60, "queue_size": 64},
    "prefix": {"lookahead_tokens": 0, "state_snapshots": "block"}
  }
}
JSON

cat > "$TMP/kv-decode.json" <<'JSON'
{
  "kv_connector": "NanoMooncakeConnector",
  "kv_role": "kv_consumer",
  "kv_connector_extra_config": {
    "transfer": {"notify_timeout_s": 60}
  }
}
JSON

echo "== start mooncake master =="
"$ROOT/.venv/bin/mooncake_master" \
  --rpc_port="$RPC_PORT" --metrics_port="$METRICS_PORT" --logtostderr=false \
  > "$TMP/master.log" 2>&1 &
PIDS+=($!)
sleep 3

echo "== start pooled prefill worker on device 0 =="
MOONCAKE_CONFIG_PATH="$TMP/mooncake-prefill.json" \
  "$PY" scripts/run_internal_worker.py \
  --model "$MODEL" --host 127.0.0.1 --port "$PREFILL_PORT" \
  --role prefill --device-id 0 --worker-id pool-prefill \
  --kv-transfer-config "$TMP/kv-prefill.json" \
  --max-num-seqs 8 --max-model-len 2048 --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.35 --enforce-eager \
  > "$TMP/prefill.log" 2>&1 &
P_PID=$!
PIDS+=("$P_PID")

echo "== start decode worker on device 1 =="
MOONCAKE_CONFIG_PATH="$TMP/mooncake-decode.json" \
  "$PY" scripts/run_internal_worker.py \
  --model "$MODEL" --host 127.0.0.1 --port "$DECODE_PORT" \
  --role decode --device-id 1 --worker-id pool-decode \
  --kv-transfer-config "$TMP/kv-decode.json" \
  --max-num-seqs 8 --max-model-len 2048 --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.35 --enforce-eager \
  > "$TMP/decode.log" 2>&1 &
D_PID=$!
PIDS+=("$D_PID")

echo "== wait for workers =="
wait_worker prefill "http://127.0.0.1:$PREFILL_PORT/internal/info" "$TMP/prefill.log" "$P_PID" 180
wait_worker decode "http://127.0.0.1:$DECODE_PORT/internal/info" "$TMP/decode.log" "$D_PID" 180

echo "== worker info =="
"$PY" - "$PREFILL_PORT" "$DECODE_PORT" <<'PY'
import json, sys, urllib.request

infos = {}
for name, port in (("prefill", sys.argv[1]), ("decode", sys.argv[2])):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/internal/info") as handle:
        infos[name] = json.load(handle)
    info = infos[name]
    print(name, {
        "role": info["role"],
        "scope": info["kv_scope"],
        "state": info["kv_has_state"],
        "capabilities": info["kv_capabilities"],
    })
assert infos["prefill"]["kv_capabilities"]["pool"] is True
assert infos["prefill"]["kv_capabilities"]["transfer_engine"] is True
assert infos["prefill"]["kv_fingerprint"] == infos["decode"]["kv_fingerprint"]
PY

echo "== start nanorouter (pd, pool-aware) =="
NANO_ROUTER_DEBUG_PREFIX=1 "$ROUTER" \
  --listen "127.0.0.1:$ROUTER_PORT" \
  --mode pd \
  --model "$MODEL" \
  --prefill "http://127.0.0.1:$PREFILL_PORT" \
  --decode "http://127.0.0.1:$DECODE_PORT" \
  --tokenizer "$MODEL" \
  --policy prefix_aware \
  --request-timeout-ms 300000 \
  --mooncake-config "$TMP/mooncake-router.json" \
  --mooncake-library "$LIB" \
  > "$TMP/router.log" 2>&1 &
PIDS+=($!)

wait_http "http://127.0.0.1:$ROUTER_PORT/health" 120 || { tail -120 "$TMP/router.log"; exit 1; }

echo "== build a 600-token prompt =="
"$PY" - "$MODEL" "$TMP/request.json" <<'PY'
import json, sys
from transformers import AutoTokenizer

model, path = sys.argv[1], sys.argv[2]
tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
text = (
    "The harbor was quiet at dawn and the fishing boats returned one by one, "
    "their lights fading as the sun climbed over the eastern hills. "
)
text = text * 40
ids = tokenizer.encode(text, add_special_tokens=True)
ids = ids[:600]
assert 513 <= len(ids) < 769, len(ids)
json.dump(
    {"model": model, "prompt": ids, "max_tokens": 8, "temperature": 0},
    open(path, "w"),
)
print("prompt_tokens", len(ids))
PY

run_request() {
  local label="$1"
  local response="$2"
  local http_code
  http_code=$(curl -sS -o "$response" -w '%{http_code}' \
    "http://127.0.0.1:$ROUTER_PORT/v1/completions" \
    -H 'Content-Type: application/json' \
    -d @"$TMP/request.json")
  echo "$label http_code=$http_code"
  cat "$response"
  [[ "$http_code" == 2* ]]
}

echo "== first request (populates the pool) =="
run_request first "$TMP/first.json"
wait_log "$TMP/prefill.log" "KV pool put complete" 120
grep -h "KV pool put submitted\|KV pool put complete" "$TMP/prefill.log" | tail -4

echo "== inspect pool keys =="
SCOPE=$("$PY" - "$PREFILL_PORT" <<'PY'
import json, sys, urllib.request
with urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/internal/info") as handle:
    print(json.load(handle)["kv_scope"])
PY
)
"$PY" scripts/inspect_pool_keys.py \
  --config "$TMP/mooncake-router.json" \
  --scope "$SCOPE" \
  --block-size 256 \
  --tokens-json "$TMP/request.json"

echo "== second request (expected pool hit) =="
run_request second "$TMP/second.json"
grep -h "KV pool hit\|KV pool prefill\|TE handoff\|TE notify released" "$TMP/prefill.log" | tail -8
if ! grep -q "KV pool hit: blocks=2" "$TMP/prefill.log"; then
  echo "second request did not hit two pooled blocks" >&2
  exit 1
fi
if ! grep -q "KV pool prefill: prefix_tokens=512 remaining=88" "$TMP/prefill.log"; then
  echo "second request did not report a reduced prefill" >&2
  exit 1
fi

echo "== compare responses =="
"$PY" - "$TMP/first.json" "$TMP/second.json" <<'PY'
import json, sys

first = json.load(open(sys.argv[1]))
second = json.load(open(sys.argv[2]))
for label, payload in (("first", first), ("second", second)):
    choice = (payload.get("choices") or [{}])[0]
    print(label, "text=", repr(choice.get("text")), "usage=", payload.get("usage"))
    assert choice, payload
    assert payload["usage"]["prompt_tokens"] == 600, payload["usage"]
assert first["choices"][0]["text"] == second["choices"][0]["text"]
PY

echo "== transfer evidence =="
grep -h "TE pull complete" "$TMP/decode.log" | tail -4
if ! grep -q "TE pull complete" "$TMP/decode.log"; then
  echo "decode worker reported no TE pull" >&2
  exit 1
fi

echo "2P POOL CHECKS PASSED"
