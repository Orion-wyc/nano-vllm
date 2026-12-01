#!/usr/bin/env bash
# Run the nanorouter foundation checks on the remote NPU after npu-dev sync.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export NANOROUTER_VENV="$ROOT/.venv"
export NANOROUTER_MASTER_BIN="$ROOT/.venv/bin/mooncake_master"
export MOONCAKE_STORE_LIBRARY="$ROOT/.venv/lib/python3.12/site-packages/mooncake/libmooncake_store.so"

echo "== NPU availability =="
"$ROOT/.venv/bin/python" - <<'PY'
import torch
import torch_npu
import mooncake

print("torch", torch.__version__)
print("torch_npu", torch_npu.__version__)
print("npu_available", torch.npu.is_available())
print("device_count", torch.npu.device_count())
print("mooncake", mooncake.__file__)
PY

echo "== Python tests =="
"$ROOT/.venv/bin/python" -m pytest -q

echo "== Native query on NPU =="
NANOROUTER_PROBE_BIN="$ROOT/.npu-bin/store_probe" \
  "$ROOT/.venv/bin/python" "$ROOT/scripts/verify_nanorouter_native_query.py" --json

echo "== Prefix match on NPU =="
NANOROUTER_PROBE_BIN="$ROOT/.npu-bin/prefix_probe" \
  "$ROOT/.venv/bin/python" "$ROOT/scripts/verify_nanorouter_prefix_match.py" --json

echo "NPU CHECKS PASSED"
