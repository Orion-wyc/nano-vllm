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

echo "== Python contract tests =="
"$PYTHON" -m pytest \
  tests/test_layout.py \
  tests/test_kv_transfer_config.py \
  tests/test_prefix_key_parity.py \
  -q

echo "== Python lint =="
"$PYTHON" -m ruff check \
  nanovllm/serving/layout.py \
  nanovllm/serving/kv_transfer_config.py \
  scripts/verify_nanorouter_prereq.py \
  scripts/verify_nanorouter_native_query.py \
  tests/test_layout.py \
  tests/test_kv_transfer_config.py \
  tests/test_prefix_key_parity.py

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
MOONCAKE_CONFIG_PATH="$TMP_CONFIG" "$PYTHON" scripts/verify_nanorouter_prereq.py

echo "== Native query end-to-end =="
"$PYTHON" scripts/verify_nanorouter_native_query.py

echo "== Prefix match end-to-end =="
"$PYTHON" scripts/verify_nanorouter_prefix_match.py

echo "ALL CHECKS PASSED"
