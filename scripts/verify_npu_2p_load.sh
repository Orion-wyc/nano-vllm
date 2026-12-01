#!/usr/bin/env bash
# Load test the 2P A3 P/D deployment with pooled prefixes.
#
# The deployment uses a 4096-token model context and 32 sequences so the load
# generator can mix short unique prompts with repeated 1024/2048-token
# prefixes at concurrency 8.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${NANO_VLLM_MODEL:-/home/developer/models/models/Qwen--Qwen3.5-0.8B/snapshots/master}"
PY="$ROOT/.venv/bin/python"
ROUTER="$ROOT/.npu-bin/nanorouter"
LIB="$ROOT/.venv/lib/python3.12/site-packages/mooncake/libmooncake_store.so"
PREFILL_PORT=18401
DECODE_PORT=18402
ROUTER_PORT=18083
REQUESTS="${NANO_LOAD_REQUESTS:-40}"
CONCURRENCY="${NANO_LOAD_CONCURRENCY:-8}"
MAX_TOKENS="${NANO_LOAD_MAX_TOKENS:-32}"

TMP="${NANO_LOAD_TMP:-/tmp/nano-load-run}"
rm -rf "$TMP"
mkdir -p "$TMP"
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
  mkdir -p /tmp/nano-2p-load-last
  cp "$TMP"/*.log "$TMP"/*.json 2>/dev/null || true
  rm -rf "$TMP"
}
trap cleanup EXIT

free_port() {
  "$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'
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

wait_http() {
  local url="$1" timeout="${2:-120}" start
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

write_config() {
  local path="$1" hostname="$2" protocol="$3" segment="$4"
  cat > "$path" <<JSON
{
  "local_hostname": "$hostname",
  "metadata_server": "P2PHANDSHAKE",
  "global_segment_size": "$segment",
  "local_buffer_size": "128MB",
  "protocol": "$protocol",
  "device_name": "",
  "master_server_address": "127.0.0.1:$RPC_PORT",
  "tenant_id": "default"
}
JSON
}

RPC_PORT=$(free_port)
METRICS_PORT=$(free_port)
write_config "$TMP/mooncake-router.json" "127.0.0.1" "tcp" "1GB"
write_config "$TMP/mooncake-prefill.json" "127.0.0.2" "${NANO_TE_PROTOCOL:-ascend}" "8GB"
write_config "$TMP/mooncake-decode.json" "127.0.0.3" "${NANO_TE_PROTOCOL:-ascend}" "2GB"

cat > "$TMP/kv-prefill.json" <<'JSON'
{
  "kv_connector": "NanoMooncakeStoreConnector",
  "kv_role": "kv_producer",
  "kv_connector_extra_config": {
    "pool": {
      "enabled": true,
      "ttl_s": 1800,
      "replica_num": 1,
      "max_batch_keys": 256,
      "register_alignment": 2097152
    },
    "transfer": {"notify_timeout_s": 120, "queue_size": 128},
    "prefix": {"lookahead_tokens": 0, "state_snapshots": "block"}
  }
}
JSON

cat > "$TMP/kv-decode.json" <<'JSON'
{
  "kv_connector": "NanoMooncakeConnector",
  "kv_role": "kv_consumer",
  "kv_connector_extra_config": {
    "transfer": {"notify_timeout_s": 120, "queue_size": 128}
  }
}
JSON

echo "== start mooncake master =="
"$ROOT/.venv/bin/mooncake_master" \
  --rpc_port="$RPC_PORT" --metrics_port="$METRICS_PORT" --logtostderr=false \
  > "$TMP/master.log" 2>&1 &
PIDS+=($!)
sleep 3

echo "== start pooled prefill worker (device 0) =="
MOONCAKE_CONFIG_PATH="$TMP/mooncake-prefill.json" \
  "$PY" scripts/run_internal_worker.py \
  --model "$MODEL" --host 127.0.0.1 --port "$PREFILL_PORT" \
  --role prefill --device-id 0 --worker-id load-prefill \
  --kv-transfer-config "$TMP/kv-prefill.json" \
  --max-num-seqs 32 --max-model-len 4096 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.40 --enforce-eager \
  > "$TMP/prefill.log" 2>&1 &
P_PID=$!
PIDS+=("$P_PID")

echo "== start decode worker (device 1) =="
MOONCAKE_CONFIG_PATH="$TMP/mooncake-decode.json" \
  "$PY" scripts/run_internal_worker.py \
  --model "$MODEL" --host 127.0.0.1 --port "$DECODE_PORT" \
  --role decode --device-id 1 --worker-id load-decode \
  --kv-transfer-config "$TMP/kv-decode.json" \
  --max-num-seqs 32 --max-model-len 4096 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.40 --enforce-eager \
  > "$TMP/decode.log" 2>&1 &
D_PID=$!
PIDS+=("$D_PID")

echo "== wait for workers =="
wait_worker prefill "http://127.0.0.1:$PREFILL_PORT/internal/info" "$TMP/prefill.log" "$P_PID" 240
wait_worker decode "http://127.0.0.1:$DECODE_PORT/internal/info" "$TMP/decode.log" "$D_PID" 240

echo "== start nanorouter (pd) =="
NANO_ROUTER_DEBUG_PREFIX=1 "$ROUTER" \
  --listen "127.0.0.1:$ROUTER_PORT" \
  --mode pd \
  --model "$MODEL" \
  --prefill "http://127.0.0.1:$PREFILL_PORT" \
  --decode "http://127.0.0.1:$DECODE_PORT" \
  --tokenizer "$MODEL" \
  --policy prefix_aware \
  --request-timeout-ms 600000 \
  --mooncake-config "$TMP/mooncake-router.json" \
  --mooncake-library "$LIB" \
  > "$TMP/router.log" 2>&1 &
PIDS+=($!)

wait_http "http://127.0.0.1:$ROUTER_PORT/health" 120 || { tail -120 "$TMP/router.log"; exit 1; }

echo "== run load: requests=$REQUESTS concurrency=$CONCURRENCY max_tokens=$MAX_TOKENS =="
"$PY" scripts/loadtest_npu_2p.py \
  --router-url "http://127.0.0.1:$ROUTER_PORT" \
  --model "$MODEL" \
  --requests "$REQUESTS" \
  --concurrency "$CONCURRENCY" \
  --max-tokens "$MAX_TOKENS" \
  --prefill-log "$TMP/prefill.log" \
  --output "$TMP/load.json" | tee "$TMP/load-stdout.json"

echo "== prefix evidence =="
POOL_HITS=$(grep -c "KV pool hit" "$TMP/prefill.log" || true)
POOL_MISSES=$(grep -c "KV pool miss" "$TMP/prefill.log" || true)
echo "prefill_pool_hits=$POOL_HITS prefill_pool_misses=$POOL_MISSES"
grep -h "KV pool hit:" "$TMP/prefill.log" | tail -5
grep -h "KV pool prefill" "$TMP/prefill.log" | tail -5

"$PY" - "$TMP/load.json" <<'PY'
import json, sys

summary = json.load(open(sys.argv[1]))
prefix = summary.get("prefix", {})
assert summary["ok"] > 0, summary
assert summary["failed"] == 0, summary
assert prefix.get("hit_requests", 0) > 0, summary
assert prefix.get("hit_rate", 0) >= 0.5, summary
print("hit_rate", prefix.get("hit_rate"))
PY

echo "2P LOAD CHECKS PASSED"
