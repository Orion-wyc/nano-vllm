#!/usr/bin/env python3
"""End-to-end check for the nanorouter native prefix query path.

The script starts a temporary `mooncake_master`, writes one key through the
Python Mooncake client, then runs the Rust `store_probe` binary against the
same master while the writer client is still alive. The expected result is
``[true, false]`` for an existing and a missing key.

Usage:
    .venv/bin/python scripts/verify_nanorouter_native_query.py
    .venv/bin/python scripts/verify_nanorouter_native_query.py --json
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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
        ROOT / "nanorouter" / "target" / "debug" / "store_probe",
    )
)
EXISTING_KEY = "nano:verify:existing"
MISSING_KEY = "nano:verify:missing"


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


def _build_probe() -> None:
    subprocess.run(
        ["cargo", "build", "--bin", "store_probe"],
        cwd=ROOT / "nanorouter",
        check=True,
        capture_output=True,
        text=True,
    )


def _run_probe(config_path: Path) -> dict:
    completed = subprocess.run(
        [
            str(PROBE_BIN),
            "--config",
            str(config_path),
            "--library",
            str(STORE_LIBRARY),
            "--key",
            EXISTING_KEY,
            "--key",
            MISSING_KEY,
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    output = completed.stdout.strip()
    if not output:
        raise RuntimeError(f"store_probe produced no JSON\nstderr:\n{completed.stderr}")
    return json.loads(output.splitlines()[-1])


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
    if not all(item["ok"] for item in checks):
        return _finish(checks, args.json)

    if PROBE_BIN.is_file():
        record("probe_binary", True, str(PROBE_BIN))
    else:
        try:
            _build_probe()
        except subprocess.CalledProcessError as exc:
            record("probe_build", False, (exc.stderr or str(exc))[-800:])
            return _finish(checks, args.json)
        record("probe_binary", PROBE_BIN.is_file(), str(PROBE_BIN))
        if not PROBE_BIN.is_file():
            return _finish(checks, args.json)

    from mooncake.store import MooncakeDistributedStore

    rpc_port = _free_port()
    metrics_port = _free_port()
    with tempfile.TemporaryDirectory(prefix="nanorouter-native-") as tmp:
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
        master = subprocess.Popen(
            [
                str(MASTER_BIN),
                f"--rpc_port={rpc_port}",
                f"--metrics_port={metrics_port}",
                "--logtostderr=false",
            ],
            stdout=log_path.open("w"),
            stderr=subprocess.STDOUT,
        )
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
            put_ret = store.put(EXISTING_KEY, b"verify")
            record("client_put", put_ret == 0, f"ret={put_ret}")

            # The writer client stays alive while the Rust probe queries.
            report = _run_probe(config_path)
            hits = report.get("hits")
            expected = [True, False]
            record("probe_hits", hits == expected, f"hits={hits}, expected={expected}")
            record("probe_json", True, json.dumps(report, ensure_ascii=False))

            store.close()
        finally:
            master.terminate()
            try:
                master.wait(timeout=10)
            except subprocess.TimeoutExpired:
                master.kill()
                master.wait(timeout=10)

    return _finish(checks, args.json)


def _finish(checks: list[dict[str, object]], as_json: bool) -> int:
    ok = all(bool(item["ok"]) for item in checks)
    if as_json:
        print(json.dumps({"ok": ok, "checks": checks}, ensure_ascii=False, indent=2))
    else:
        for item in checks:
            status = "PASS" if item["ok"] else "FAIL"
            print(f"[{status}] {item['name']}: {item['message']}")
        print(f"RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
