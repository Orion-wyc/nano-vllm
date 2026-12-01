#!/usr/bin/env bash
# Verify a real 2-device A3 P/D deployment:
#   prefill worker (device 0) --TE pull--> decode worker (device 1)
# nanorouter orchestrates the two stages. No pooling is enabled here.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${NANO_VLLM_MODEL:-/home/developer/models/models/Qwen--Qwen3.5-0.8B/snapshots/master}"
PY="$ROOT/.venv/bin/python"
ROUTER="$ROOT/.npu-bin/nanorouter"
LIB="$ROOT/.venv/lib/python3.12/site-packages/mooncake/libmooncake_store.so"
PREFILL_PORT=18201
DECODE_PORT=18202
ROUTER_PORT=18081

TMP="$(mktemp -d)"
PIDS=()
cleanup() {
  status=$?
  if (( status != 0 )); then
    echo "=== router.log ===" >&2; tail -160 "$TMP/router.log" >&2 || true
    echo "=== prefill.log ===" >&2; tail -200 "$TMP/prefill.log" >&2 || true
    echo "=== decode.log ===" >&2; tail -200 "$TMP/decode.log" >&2 || true
    echo "=== master.log ===" >&2; tail -40 "$TMP/master.log" >&2 || true
  fi
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  for pid in "${PIDS[@]:-}"; do
    wait "$pid" 2>/dev/null || true
  done
  mkdir -p /tmp/nano-2p-pd-last
  cp "$TMP"/*.log "$TMP"/*.json /tmp/nano-2p-pd-last/ 2>/dev/null || true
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
      tail -120 "$log" >&2 || true
      return 1
    fi
    if (( $(date +%s) - start > timeout )); then
      echo "timeout waiting for $name worker at $url" >&2
      tail -120 "$log" >&2 || true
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
  "global_segment_size": "512MB",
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
# Distinct local_hostname values keep each classic Store client's segment
# separate when several clients run on one host. Ascend P/D needs the Ascend
# transport for HBM-to-HBM pulls; the router only queries the classic Store.
write_config "$TMP/mooncake-router.json" "127.0.0.1" "tcp"
write_config "$TMP/mooncake-prefill.json" "127.0.0.2" "${NANO_TE_PROTOCOL:-ascend}"
write_config "$TMP/mooncake-decode.json" "127.0.0.3" "${NANO_TE_PROTOCOL:-ascend}"

cat > "$TMP/kv-prefill.json" <<'JSON'
{
  "kv_connector": "NanoMooncakeConnector",
  "kv_role": "kv_producer",
  "kv_connector_extra_config": {
    "transfer": {"notify_timeout_s": 60}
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

echo "== start prefill worker on device 0 =="
MOONCAKE_CONFIG_PATH="$TMP/mooncake-prefill.json" \
  "$PY" scripts/run_internal_worker.py \
  --model "$MODEL" --host 127.0.0.1 --port "$PREFILL_PORT" \
  --role prefill --device-id 0 --worker-id pd-prefill \
  --kv-transfer-config "$TMP/kv-prefill.json" \
  --max-num-seqs 1 --max-model-len 1024 --max-num-batched-tokens 1024 \
  --gpu-memory-utilization 0.35 --enforce-eager \
  > "$TMP/prefill.log" 2>&1 &
P_PID=$!
PIDS+=("$P_PID")

echo "== start decode worker on device 1 =="
MOONCAKE_CONFIG_PATH="$TMP/mooncake-decode.json" \
  "$PY" scripts/run_internal_worker.py \
  --model "$MODEL" --host 127.0.0.1 --port "$DECODE_PORT" \
  --role decode --device-id 1 --worker-id pd-decode \
  --kv-transfer-config "$TMP/kv-decode.json" \
  --max-num-seqs 1 --max-model-len 1024 --max-num-batched-tokens 1024 \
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
        "block": info["kv_block_size"],
        "fingerprint": info["kv_fingerprint"][:16],
        "capabilities": info["kv_capabilities"],
    })
assert infos["prefill"]["role"] == "prefill", infos["prefill"]
assert infos["decode"]["role"] == "decode", infos["decode"]
assert infos["prefill"]["kv_fingerprint"] == infos["decode"]["kv_fingerprint"]
assert infos["prefill"]["kv_capabilities"]["transfer_engine"] is True
assert infos["decode"]["kv_capabilities"]["transfer_engine"] is True
PY

echo "== start nanorouter (pd) =="
"$ROUTER" \
  --listen "127.0.0.1:$ROUTER_PORT" \
  --mode pd \
  --model "$MODEL" \
  --prefill "http://127.0.0.1:$PREFILL_PORT" \
  --decode "http://127.0.0.1:$DECODE_PORT" \
  --tokenizer "$MODEL" \
  --policy round_robin \
  --request-timeout-ms 300000 \
  --mooncake-config "$TMP/mooncake-router.json" \
  --mooncake-library "$LIB" \
  > "$TMP/router.log" 2>&1 &
PIDS+=($!)

wait_http "http://127.0.0.1:$ROUTER_PORT/health" 120 || { tail -120 "$TMP/router.log"; exit 1; }

echo "== long non-stream completion through P/D =="
"$PY" - "$MODEL" "$TMP/completion_request.json" <<'PY'
import json, sys

model, path = sys.argv[1], sys.argv[2]
sentence = (
    "The quick brown fox jumps over the lazy dog while the moon rises over "
    "the quiet harbor and the ships return one by one. "
)
prompt = "Summarize the following passage in one sentence:\n\n" + sentence * 12
json.dump(
    {
        "model": model,
        "prompt": prompt,
        "max_tokens": 8,
        "temperature": 0,
    },
    open(path, "w"),
)
PY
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
assert payload["usage"]["prompt_tokens"] > 256, payload["usage"]
assert payload["usage"]["completion_tokens"] >= 1, payload["usage"]
PY

echo "== streaming chat through P/D =="
"$PY" - "$MODEL" "$TMP/chat_request.json" <<'PY'
import json, sys

json.dump(
    {
        "model": sys.argv[1],
        "messages": [{"role": "user", "content": "Name three colors."}],
        "max_tokens": 4,
        "temperature": 0,
        "stream": True,
    },
    open(sys.argv[2], "w"),
)
PY
CHAT=$(curl -N -sS "http://127.0.0.1:$ROUTER_PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d @"$TMP/chat_request.json")
printf '%s\n' "$CHAT" | tail -6
if printf '%s' "$CHAT" | grep -q '"error"'; then
  echo "chat completion returned an error" >&2
  exit 1
fi
if ! printf '%s' "$CHAT" | grep -q 'data: \[DONE\]'; then
  echo "stream did not terminate with [DONE]" >&2
  exit 1
fi

echo "== transfer evidence =="
sleep 2
for pattern in "TE handoff" "TE notify released transfers"; do
  if ! grep -q "$pattern" "$TMP/prefill.log"; then
    echo "missing prefill log marker: $pattern" >&2
    tail -80 "$TMP/prefill.log" >&2
    exit 1
  fi
done
if ! grep -q "TE pull complete" "$TMP/decode.log"; then
  echo "missing decode log marker: TE pull complete" >&2
  tail -120 "$TMP/decode.log" >&2
  exit 1
fi
grep -h "TE handoff\|TE notify released" "$TMP/prefill.log" | tail -5
grep -h "TE pull complete" "$TMP/decode.log" | tail -5

echo "2P PD CHECKS PASSED"
