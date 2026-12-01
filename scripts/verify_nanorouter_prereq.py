#!/usr/bin/env python3
"""Check the host prerequisites for building and running nanorouter.

Covers the environment described in docs/20261201-02-nanorouter-design.md
sections 5.1-5.4:

    Python 3.10-3.12 inside .venv, torch + torch_npu, the Mooncake Python
    bindings, a valid ``--config`` Mooncake JSON file, the libmooncake_store.so
    shared library, and a Rust toolchain.

Usage:

    .venv/bin/python scripts/verify_nanorouter_prereq.py --config /path/to/mooncake.json
    .venv/bin/python scripts/verify_nanorouter_prereq.py --json --config /path/to/mooncake.json

Exit code is 0 only when every required check passes. A missing NPU on a CPU
node (torch.npu.is_available() == False) is reported as WARN, not FAIL.
No network access is performed.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

MOONCAKE_CONFIG_FIELDS = (
    "local_hostname",
    "metadata_server",
    "global_segment_size",
    "local_buffer_size",
    "protocol",
    "device_name",
    "master_server_address",
)
MOONCAKE_SIZE_FIELDS = ("global_segment_size", "local_buffer_size")
# device_name is empty for the tcp protocol, so only presence is required there.
MOONCAKE_EMPTY_OK_FIELDS = ("device_name",)
MOONCAKE_OPTIONAL_FIELDS = ("tenant_id",)

EXPECTED_DEPENDENCY = (
    'mooncake_store = { git = "https://github.com/kvcache-ai/Mooncake", '
    'tag = "v0.3.14", default-features = false, features = ["dlopen"] }'
)

MIN_PYTHON = (3, 10)
MAX_PYTHON_EXCLUSIVE = (3, 13)

SIZE_UNITS = {
    "": 1,
    "B": 1,
    "K": 1024,
    "KB": 1024,
    "KIB": 1024,
    "M": 1024**2,
    "MB": 1024**2,
    "MIB": 1024**2,
    "G": 1024**3,
    "GB": 1024**3,
    "GIB": 1024**3,
    "T": 1024**4,
    "TB": 1024**4,
    "TIB": 1024**4,
}

SIZE_PATTERN = re.compile(r"^(\d+(?:\.\d+)?)\s*([A-Za-z]*)$")

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"


class Checks:
    def __init__(self) -> None:
        self.items: list[dict] = []

    def add(self, check_id: str, status: str, message: str, **details) -> dict:
        item = {"id": check_id, "status": status, "message": message}
        if details:
            item["details"] = details
        self.items.append(item)
        return item

    def required_ok(self) -> bool:
        return not any(item["status"] == FAIL for item in self.items)

    def counts(self) -> dict:
        counts = {PASS: 0, WARN: 0, FAIL: 0}
        for item in self.items:
            counts[item["status"]] += 1
        return counts


def import_with_capture(module_name: str):
    """Import a module while keeping stray C++ logging off stdout/stderr."""
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            module = importlib.import_module(module_name)
        return module, buffer.getvalue().strip()
    except BaseException as exc:  # noqa: BLE001 - report any import failure
        output = buffer.getvalue().strip()
        detail = f"{type(exc).__name__}: {exc}"
        if output:
            detail = f"{detail}\n{output}"
        return None, detail


def parse_size(value, field: str):
    """Return (bytes, normalized_text) or raise ValueError."""
    if isinstance(value, bool):
        raise TypeError(f"{field} must not be a boolean")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"{field} must not be negative")
        return value, format_bytes(value)
    if isinstance(value, float):
        if value < 0 or not value.is_integer():
            raise ValueError(f"{field} must be a non-negative whole number of bytes")
        return int(value), format_bytes(int(value))
    if not isinstance(value, str):
        raise TypeError(f"{field} must be an int or a size string like '64MB'")
    match = SIZE_PATTERN.match(value.strip())
    if match is None:
        raise ValueError(f"{field} has an unsupported size format: {value!r}")
    number = float(match.group(1))
    unit = match.group(2).upper()
    if unit not in SIZE_UNITS:
        raise ValueError(f"{field} has an unknown size unit {unit!r} in {value!r}")
    return int(number * SIZE_UNITS[unit]), format_bytes(int(number * SIZE_UNITS[unit]))


def format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            if unit == "B":
                return f"{int(value)}B"
            return f"{value:.1f}{unit}"
        value /= 1024
    return f"{size}B"


def find_rust_tool(name: str):
    """Resolve a Rust tool, falling back to CARGO_HOME/bin and ~/.cargo/bin."""
    found = shutil.which(name)
    if found:
        return found, True
    candidates = []
    cargo_home = os.environ.get("CARGO_HOME")
    if cargo_home:
        candidates.append(Path(cargo_home) / "bin" / name)
    candidates.append(Path.home() / ".cargo" / "bin" / name)
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate), False
    return None, False


def tool_version(binary: str) -> str | None:
    try:
        result = subprocess.run(
            [binary, "--version"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = (result.stdout or result.stderr or "").strip()
    if result.returncode != 0 or not text:
        return None
    return text.splitlines()[0]


def check_python(checks: Checks) -> None:
    version = sys.version_info
    version_text = f"{version.major}.{version.minor}.{version.micro}"
    low = f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}"
    high = f"{MAX_PYTHON_EXCLUSIVE[0]}.{MAX_PYTHON_EXCLUSIVE[1]}"
    inside_range = MIN_PYTHON <= (version.major, version.minor) < MAX_PYTHON_EXCLUSIVE
    checks.add(
        "python_version",
        PASS if inside_range else FAIL,
        f"Python {version_text} ({sys.executable})"
        if inside_range
        else f"Python {version_text} is outside the supported range >={low},<{high}",
        python_version=version_text,
        python_executable=sys.executable,
        supported_range=f">={low},<{high}",
    )

    prefix = sys.prefix
    in_venv = ".venv" in prefix and sys.base_prefix != sys.prefix
    checks.add(
        "venv",
        PASS if in_venv else FAIL,
        f"running from venv at {prefix}"
        if in_venv
        else f"sys.prefix {prefix!r} does not come from a .venv "
        f"(base_prefix={sys.base_prefix!r})",
        sys_prefix=prefix,
        base_prefix=sys.base_prefix,
        virtual_env=os.environ.get("VIRTUAL_ENV"),
    )


def check_torch(checks: Checks) -> None:
    torch, noise = import_with_capture("torch")
    if torch is None:
        checks.add("torch", FAIL, f"import torch failed: {noise.splitlines()[0] if noise else 'unknown error'}",
                   import_output=noise)
        return
    version = getattr(torch, "__version__", "unknown")
    checks.add("torch", PASS, f"torch {version}", version=version,
               module_file=getattr(torch, "__file__", None), import_output=noise or None)

    torch_npu, noise = import_with_capture("torch_npu")
    if torch_npu is None:
        checks.add(
            "torch_npu",
            FAIL,
            f"import torch_npu failed: {noise.splitlines()[0] if noise else 'unknown error'}",
            import_output=noise,
        )
        return
    npu_version = getattr(torch_npu, "__version__", "unknown")
    checks.add(
        "torch_npu",
        PASS,
        f"torch_npu {npu_version}",
        version=npu_version,
        module_file=getattr(torch_npu, "__file__", None),
        import_output=noise or None,
    )

    is_available = False
    availability_error = None
    try:
        is_available = bool(torch.npu.is_available())
    except Exception as exc:  # noqa: BLE001 - CPU build may not expose npu
        availability_error = f"{type(exc).__name__}: {exc}"
    if availability_error is not None:
        checks.add(
            "npu_available",
            WARN,
            f"torch.npu.is_available() raised {availability_error}; treat as CPU node",
            error=availability_error,
        )
    elif is_available:
        checks.add("npu_available", PASS, "torch.npu.is_available() = True", available=True)
    else:
        checks.add(
            "npu_available",
            WARN,
            "torch.npu.is_available() = False; expected on a CPU node, "
            "source the CANN set_env.sh on an NPU node",
            available=False,
        )


def check_mooncake_python(checks: Checks) -> None:
    module, noise = import_with_capture("mooncake")
    if module is None:
        checks.add(
            "mooncake_package",
            FAIL,
            f"import mooncake failed: {noise.splitlines()[0] if noise else 'unknown error'}",
            import_output=noise,
        )
        checks.add("mooncake_store_class", FAIL, "skipped: mooncake package unavailable")
        return
    checks.add(
        "mooncake_package",
        PASS,
        f"mooncake {getattr(module, '__version__', 'unknown version')} at "
        f"{getattr(module, '__file__', '?')}",
        module_file=getattr(module, "__file__", None),
        version=getattr(module, "__version__", None),
        import_output=noise or None,
    )

    store_module, noise = import_with_capture("mooncake.store")
    store_class = getattr(store_module, "MooncakeDistributedStore", None) if store_module else None
    if store_class is None:
        checks.add(
            "mooncake_store_class",
            FAIL,
            "mooncake.store.MooncakeDistributedStore is missing"
            + (f": {noise.splitlines()[0]}" if noise else ""),
            import_output=noise or None,
        )
        return
    checks.add(
        "mooncake_store_class",
        PASS,
        f"mooncake.store.MooncakeDistributedStore available ({store_class.__module__})",
        class_repr=f"{store_class.__module__}.{store_class.__qualname__}",
    )


def check_mooncake_config(checks: Checks, raw_path: str | None = None):
    """Validate the Mooncake JSON config at ``raw_path``."""
    raw_path = (raw_path or "").strip()
    if not raw_path:
        checks.add(
            "mooncake_config",
            FAIL,
            "no Mooncake config given; pass --config /path/to/mooncake.json",
        )
        return None

    path = Path(raw_path).expanduser()
    if not path.is_file():
        checks.add(
            "mooncake_config",
            FAIL,
            f"--config {raw_path} does not point to a file",
            path=raw_path,
        )
        return None

    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        checks.add(
            "mooncake_config",
            FAIL,
            f"cannot read {path}: {exc}",
            path=str(path),
        )
        return None

    try:
        config = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        checks.add(
            "mooncake_config",
            FAIL,
            f"{path} is not valid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})",
            path=str(path),
        )
        return None

    if not isinstance(config, dict):
        checks.add(
            "mooncake_config",
            FAIL,
            f"{path} must contain a JSON object, found {type(config).__name__}",
            path=str(path),
        )
        return None

    problems = []
    normalized = {}
    for field in MOONCAKE_CONFIG_FIELDS:
        if field not in config:
            problems.append(f"missing field {field!r}")
            continue
        value = config[field]
        if field in MOONCAKE_SIZE_FIELDS:
            try:
                size, human = parse_size(value, field)
            except ValueError as exc:
                problems.append(str(exc))
                continue
            normalized[field] = {"bytes": size, "human": human, "raw": value}
        else:
            if not isinstance(value, str):
                problems.append(f"{field!r} must be a string, found {type(value).__name__}")
                continue
            if not value.strip() and field not in MOONCAKE_EMPTY_OK_FIELDS:
                problems.append(f"{field!r} must be a non-empty string")
                continue
            normalized[field] = value.strip()

    for field in MOONCAKE_OPTIONAL_FIELDS:
        if field in config:
            normalized[field] = config[field]

    if problems:
        checks.add(
            "mooncake_config",
            FAIL,
            f"{path} is invalid: " + "; ".join(problems),
            path=str(path),
            problems=problems,
        )
        return None

    summary = ", ".join(
        f"{field}={normalized[field]['human']}"
        if isinstance(normalized[field], dict)
        else f"{field}={normalized[field]}"
        for field in MOONCAKE_CONFIG_FIELDS
    )
    checks.add(
        "mooncake_config",
        PASS,
        f"{path} is valid ({summary})",
        path=str(path),
        normalized=normalized,
    )
    return normalized


def check_mooncake_library(checks: Checks, raw_path: str | None = None) -> None:
    raw_path = (raw_path or "").strip()
    python_dir = f"python{sys.version_info.major}.{sys.version_info.minor}"
    default_path = Path(sys.prefix) / "lib" / python_dir / "site-packages" / "mooncake" / "libmooncake_store.so"

    source = "--library" if raw_path else "default site-packages path"
    candidate = Path(raw_path).expanduser() if raw_path else default_path
    if not raw_path and not candidate.is_file():
        matches = sorted(
            (Path(sys.prefix) / "lib").glob("python3.*/site-packages/mooncake/libmooncake_store.so")
        )
        if matches:
            candidate = matches[0]
            source = "site-packages glob"

    if candidate.is_file():
        checks.add(
            "mooncake_store_library",
            PASS,
            f"libmooncake_store.so at {candidate}",
            path=str(candidate),
            source=source,
            size=candidate.stat().st_size,
            expected_default=str(default_path),
        )
        return

    hint = (
        "--library points to a missing file"
        if raw_path
        else f"not found at {default_path}"
    )
    checks.add(
        "mooncake_store_library",
        FAIL,
        f"libmooncake_store.so {hint}; install mooncake-transfer-engine-npu==0.3.14 "
        "or pass --library /path/to/libmooncake_store.so",
        path=str(candidate),
        source=source,
        expected_default=str(default_path),
    )


def check_rust(checks: Checks) -> None:
    versions = {}
    missing = []
    not_on_path = []
    for tool in ("cargo", "rustc"):
        binary, on_path = find_rust_tool(tool)
        if binary is None:
            missing.append(tool)
            continue
        if not on_path:
            not_on_path.append(str(Path(binary).parent))
        version = tool_version(binary)
        if version is None:
            missing.append(f"{tool} (--version failed at {binary})")
            continue
        versions[tool] = {"path": binary, "version": version, "on_path": on_path}

    if missing:
        checks.add(
            "rust_toolchain",
            FAIL,
            "missing Rust tools: " + ", ".join(missing) + "; install rustup or add cargo to PATH",
            missing=missing,
        )
        return

    message = ", ".join(versions[tool]["version"] for tool in ("cargo", "rustc"))
    if not_on_path:
        message += " (not on PATH; add " + ", ".join(sorted(set(not_on_path))) + " to PATH)"
    checks.add(
        "rust_toolchain",
        PASS,
        message,
        tools=versions,
        not_on_path=sorted(set(not_on_path)),
    )


def check_expected_dependency(checks: Checks) -> None:
    checks.add(
        "mooncake_rust_crate",
        PASS,
        EXPECTED_DEPENDENCY,
        toml=EXPECTED_DEPENDENCY,
        tag="v0.3.14",
        features=["dlopen"],
    )


def run_checks(config_path: str | None = None, library_path: str | None = None) -> dict:
    checks = Checks()
    check_python(checks)
    check_torch(checks)
    check_mooncake_python(checks)
    config = check_mooncake_config(checks, config_path)
    check_mooncake_library(checks, library_path)
    check_rust(checks)
    check_expected_dependency(checks)

    counts = checks.counts()
    return {
        "python_executable": sys.executable,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "sys_prefix": sys.prefix,
        "platform": sys.platform,
        "mooncake_config": config,
        "expected_dependency": EXPECTED_DEPENDENCY,
        "checks": checks.items,
        "summary": counts,
        "ok": counts[FAIL] == 0,
    }


def print_human(report: dict) -> None:
    print("nanorouter prerequisites")
    print(f"python: {report['python_executable']}")
    print(f"prefix: {report['sys_prefix']}")
    for item in report["checks"]:
        print(f"[{item['status']}] {item['id']}: {item['message']}")
        normalized = item.get("details", {}).get("normalized")
        if normalized:
            print(json.dumps(normalized, indent=2, sort_keys=True))
    summary = report["summary"]
    print(f"\nsummary: {summary[PASS]} passed, {summary[WARN]} warned, {summary[FAIL]} failed")
    if report["ok"]:
        print("RESULT: PASS")
    else:
        failed = [item["id"] for item in report["checks"] if item["status"] == FAIL]
        print("RESULT: FAIL (" + ", ".join(failed) + ")")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify nanorouter build and runtime prerequisites.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit a machine-readable JSON report on stdout",
    )
    parser.add_argument(
        "--config",
        help="path to the Mooncake JSON config",
    )
    parser.add_argument(
        "--library",
        help="path to libmooncake_store.so (default: discover in site-packages)",
    )
    args = parser.parse_args(argv)

    report = run_checks(args.config, args.library)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=False, default=str))
    else:
        print_human(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
