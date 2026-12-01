#!/usr/bin/env bash
# One-command verification for the current nanorouter foundation.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="$ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "missing $PYTHON; run: python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt" >&2
  exit 1
fi

echo "== Python tests =="
"$PYTHON" -m pytest -q

echo "== Python lint =="
FILES=(
  nanovllm/serving/layout.py
  nanovllm/serving/kv_transfer_config.py
  nanovllm/serving/internal_api.py
  nanovllm/serving/transfer_engine.py
  nanovllm/serving/kv_registry.py
  nanovllm/serving/pd_handoff.py
  nanovllm/serving/te_worker.py
  nanovllm/serving/kv_pool.py
  nanovllm/serving/kv_pool_worker.py
  nanovllm/serving/pool_coordinator.py
  nanovllm/serving/worker_runtime.py
  scripts/run_internal_worker.py
  scripts/verify_nanorouter_prereq.py
  scripts/verify_nanorouter_native_query.py
  scripts/verify_nanorouter_prefix_match.py
  scripts/probe_te_register.py
  scripts/inspect_pool_keys.py
  scripts/loadtest_npu_2p.py
  tests/test_layout.py
  tests/test_kv_transfer_config.py
  tests/test_prefix_key_parity.py
  tests/test_internal_api.py
  tests/test_transfer_engine.py
  tests/test_pd_handoff.py
  tests/test_kv_pool.py
  tests/test_pool_worker.py
  tests/test_engine_held.py
  tests/test_worker_runtime.py
)
"$PYTHON" -m ruff check "${FILES[@]}"

echo "== Rust format, lint, and tests =="
(
  cd nanorouter
  cargo fmt --check
  cargo clippy --all-targets
  cargo test
)

echo "== Prerequisite report =="
TMP_CONFIG="$(mktemp)"
trap 'rm -f "$TMP_CONFIG"' EXIT
cat >"$TMP_CONFIG" <<'JSON'
{
  "local_hostname": "127.0.0.1",
  "metadata_server": "P2PHANDSHAKE",
  "global_segment_size": "1GB",
  "local_buffer_size": "64MB",
  "protocol": "tcp",
  "device_name": "",
  "master_server_address": "127.0.0.1:50051",
  "tenant_id": "default"
}
JSON
"$PYTHON" scripts/verify_nanorouter_prereq.py --config "$TMP_CONFIG"

echo "== Native query end-to-end =="
"$PYTHON" scripts/verify_nanorouter_native_query.py

echo "== Prefix match end-to-end =="
"$PYTHON" scripts/verify_nanorouter_prefix_match.py

echo "ALL CHECKS PASSED"
