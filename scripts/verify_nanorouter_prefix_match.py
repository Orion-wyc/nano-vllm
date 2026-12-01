#!/usr/bin/env python3
"""End-to-end check for the nanorouter prefix matcher.

The script starts a temporary `mooncake_master`, derives KV/state keys with
``nanovllm.serving.prefix_cache.PrefixCacheKeyBuilder``, writes them through the
Python Mooncake client, then runs the Rust ``prefix_probe`` binary while the
writer client is still alive. Each case compares the emitted ``PrefixPlan``
with the expected H/S/reason values.

Usage:
    .venv/bin/python scripts/verify_nanorouter_prefix_match.py
    .venv/bin/python scripts/verify_nanorouter_prefix_match.py --json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VENV = Path(os.environ.get("NANOROUTER_VENV", ROOT / ".venv"))
MASTER_BIN = Path(
    os.environ.get("NANOROUTER_MASTER_BIN", VENV / "bin" / "mooncake_master")
)
STORE_LIBRARY = Path(
    os.environ.get(
        "MOONCAKE_STORE_LIBRARY",
        VENV / "lib" / "python3.12" / "site-packages" / "mooncake" / "libmooncake_store.so",
    )
)
PROBE_BIN = Path(
    os.environ.get(
        "NANOROUTER_PROBE_BIN",
        ROOT / "nanorouter" / "target" / "debug" / "prefix_probe",
    )
)

BLOCK_SIZE = 4
LOOKAHEAD = 0
TOKENS = tuple(1000 + 7 * index for index in range(17))  # 4 full blocks + 1 tail
DUMMY_VALUE = b"nanorouter-prefix-verify"

@dataclass(frozen=True)
class Case:
    name: str
    tokens: tuple[int, ...]
    kv_blocks: int
    state_blocks: int
    has_state: bool
    batch_size: int = 256

    @property
    def scope(self) -> str:
        return f"verify-prefix-{self.name}"


CASES = (
    # Every candidate block and every state boundary is present.
    Case("full_hit", TOKENS, kv_blocks=4, state_blocks=4, has_state=True),
    # Same layout, but split into two-key batches to exercise chunking.
    Case(
        "full_hit_batched",
        TOKENS,
        kv_blocks=4,
        state_blocks=4,
        has_state=True,
        batch_size=2,
    ),
    # Only the first block exists; more candidates remain.
    Case("partial_hit", TOKENS, kv_blocks=1, state_blocks=1, has_state=True),
    # Only one block is a candidate, so a single block is a full hit.
    Case(
        "single_candidate",
        TOKENS[: BLOCK_SIZE + 1],
        kv_blocks=1,
        state_blocks=1,
        has_state=True,
    ),
    # All KV blocks exist, but only the first two state boundaries do.
    Case("state_missing", TOKENS, kv_blocks=4, state_blocks=2, has_state=True),
    # Layouts without state ignore state keys entirely.
    Case("no_state", TOKENS, kv_blocks=4, state_blocks=0, has_state=False),
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_port(port: int, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(f"mooncake_master did not listen on port {port} within {timeout}s")


def _find_cargo() -> str | None:
    explicit = os.environ.get("CARGO")
    if explicit:
        return explicit
    found = shutil.which("cargo")
    if found:
        return found
    candidates = [
        Path(os.environ.get("CARGO_HOME", "")) / "bin" / "cargo",
        Path.home() / ".cargo" / "bin" / "cargo",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _build_probe(cargo: str) -> None:
    subprocess.run(
        [cargo, "build", "--bin", "prefix_probe"],
        cwd=ROOT / "nanorouter",
        check=True,
        capture_output=True,
        text=True,
    )


def _run_probe(config_path: Path, case: Case) -> tuple[dict | None, str]:
    env = os.environ.copy()
    env["MOONCAKE_CONFIG_PATH"] = str(config_path)
    env["MOONCAKE_STORE_LIBRARY"] = str(STORE_LIBRARY)
    command = [
        str(PROBE_BIN),
        "--tokens",
        ",".join(str(token) for token in case.tokens),
        "--scope",
        case.scope,
        "--block-size",
        str(BLOCK_SIZE),
        "--lookahead",
        str(LOOKAHEAD),
        "--batch-size",
        str(case.batch_size),
    ]
    if case.has_state:
        command.append("--has-state")
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return None, f"exit {completed.returncode}: {(completed.stderr or '').strip()[-600:]}"
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        return None, f"no JSON stdout (stderr: {completed.stderr.strip()[-400:]})"
    try:
        return json.loads(lines[-1]), ""
    except json.JSONDecodeError as error:
        return None, f"invalid JSON {lines[-1]!r}: {error}"


def _expected_plan(builder, case: Case) -> tuple[dict, list[str]]:
    hashes = builder.block_hashes(list(case.tokens))
    candidate_blocks = (len(case.tokens) - LOOKAHEAD) // BLOCK_SIZE
    candidate_blocks = min(candidate_blocks, len(hashes))
    kv_blocks = min(case.kv_blocks, candidate_blocks)
    matched_blocks = min(kv_blocks, case.state_blocks) if case.has_state else kv_blocks
    hit_tokens = matched_blocks * BLOCK_SIZE
    reason = (
        "no_candidate"
        if candidate_blocks == 0
        else "missing_or_unconfirmed"
        if matched_blocks == 0
        else "hit"
        if matched_blocks == candidate_blocks
        else "partial_hit"
    )
    expected = {
        "prompt_tokens": len(case.tokens),
        "candidate_tokens": candidate_blocks * BLOCK_SIZE,
        "matched_blocks": matched_blocks,
        "hit_tokens": hit_tokens,
        "resume_position": max(0, hit_tokens - BLOCK_SIZE),
        "reason": reason,
        "block_hashes": hashes[:matched_blocks],
        "state_key": (
            builder.state_key(hashes[matched_blocks - 1])
            if case.has_state and matched_blocks > 0
            else None
        ),
    }
    return expected, hashes


def _compare_plan(plan: dict, expected: dict) -> list[str]:
    mismatches = []
    for field, want in expected.items():
        got = plan.get(field)
        if got != want:
            mismatches.append(f"{field}: expected {want!r}, got {got!r}")
    return mismatches


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print a JSON report")
    args = parser.parse_args()

    checks: list[dict[str, object]] = []

    def record(name: str, ok: bool, message: str) -> None:
        checks.append({"name": name, "ok": ok, "message": message})

    record("venv", VENV.is_dir(), str(VENV))
    record("master_binary", MASTER_BIN.is_file(), str(MASTER_BIN))
    record("store_library", STORE_LIBRARY.is_file(), str(STORE_LIBRARY))
    if PROBE_BIN.is_file():
        record("probe_binary", True, str(PROBE_BIN))
    else:
        cargo = _find_cargo()
        record("cargo", cargo is not None, cargo or "cargo not found")
        if cargo is None:
            return _finish(checks, args.json)
        try:
            _build_probe(cargo)
        except subprocess.CalledProcessError as exc:
            record("probe_build", False, (exc.stderr or str(exc))[-800:])
            return _finish(checks, args.json)
        record("probe_binary", PROBE_BIN.is_file(), str(PROBE_BIN))
        if not PROBE_BIN.is_file():
            return _finish(checks, args.json)

    try:
        from mooncake.store import MooncakeDistributedStore

        from nanovllm.serving.prefix_cache import PrefixCacheKeyBuilder
    except Exception as error:  # noqa: BLE001  # pragma: no cover - environment failure
        record("python_imports", False, repr(error))
        return _finish(checks, args.json)
    record("python_imports", True, "mooncake.store + nanovllm.serving.prefix_cache")

    rpc_port = _free_port()
    metrics_port = _free_port()
    with tempfile.TemporaryDirectory(prefix="nanorouter-prefix-") as tmp:
        tmp_path = Path(tmp)
        config_path = tmp_path / "mooncake.json"
        config_path.write_text(
            json.dumps(
                {
                    "local_hostname": "127.0.0.1",
                    "metadata_server": "P2PHANDSHAKE",
                    "global_segment_size": 64 << 20,
                    "local_buffer_size": 16 << 20,
                    "protocol": "tcp",
                    "device_name": "",
                    "master_server_address": f"127.0.0.1:{rpc_port}",
                    "tenant_id": "default",
                }
            )
        )
        log_path = tmp_path / "master.log"
        log_handle = log_path.open("w")
        master = subprocess.Popen(
            [
                str(MASTER_BIN),
                f"--rpc_port={rpc_port}",
                f"--metrics_port={metrics_port}",
                "--logtostderr=false",
            ],
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
        store = None
        try:
            _wait_port(rpc_port)
            record("master_start", True, f"rpc port {rpc_port}")

            store = MooncakeDistributedStore()
            setup_ret = store.setup(
                "127.0.0.1",
                "P2PHANDSHAKE",
                64 << 20,
                16 << 20,
                "tcp",
                "",
                f"127.0.0.1:{rpc_port}",
            )
            record("client_setup", setup_ret == 0, f"ret={setup_ret}")
            if setup_ret != 0:
                return _finish(checks, args.json)

            builders = {}
            for case in CASES:
                builder = PrefixCacheKeyBuilder(case.scope, BLOCK_SIZE)
                builders[case.name] = builder
                hashes = builder.block_hashes(list(case.tokens))
                kv_blocks = min(case.kv_blocks, len(hashes))
                state_blocks = min(case.state_blocks, kv_blocks)

                written: list[str] = []
                failed: list[str] = []
                for prefix_hash in hashes[:kv_blocks]:
                    key = builder.kv_key(prefix_hash)
                    written.append(key)
                    if store.put(key, DUMMY_VALUE) != 0:
                        failed.append(key)
                if case.has_state:
                    for prefix_hash in hashes[:state_blocks]:
                        key = builder.state_key(prefix_hash)
                        written.append(key)
                        if store.put(key, DUMMY_VALUE) != 0:
                            failed.append(key)
                record(
                    f"write.{case.name}",
                    not failed,
                    f"keys={len(written)} failed={len(failed)}",
                )

            # The writer client stays alive while every probe queries.
            for case in CASES:
                plan, error = _run_probe(config_path, case)
                if plan is None:
                    record(f"probe.{case.name}", False, error)
                    continue
                builder = builders[case.name]
                expected, _ = _expected_plan(builder, case)
                mismatches = _compare_plan(plan, expected)
                detail = json.dumps(plan, ensure_ascii=False, sort_keys=True)
                record(
                    f"plan.{case.name}",
                    not mismatches,
                    detail if not mismatches else "; ".join(mismatches),
                )
        finally:
            if store is not None:
                store.close()
            master.terminate()
            try:
                master.wait(timeout=10)
            except subprocess.TimeoutExpired:
                master.kill()
                master.wait(timeout=10)
            log_handle.close()

    return _finish(checks, args.json)


def _finish(checks: list[dict[str, object]], as_json: bool) -> int:
    ok = all(bool(item["ok"]) for item in checks)
    if as_json:
        print(json.dumps({"ok": ok, "checks": checks}, ensure_ascii=False))
    else:
        for item in checks:
            status = "PASS" if item["ok"] else "FAIL"
            print(f"[{status}] {item['name']}: {item['message']}")
        print(f"RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
