"""Parity gate for the nanorouter / Python prefix key contract.

The authoritative implementation is ``nanovllm/serving/prefix_cache.py``. Rust
mirrors it in ``nanorouter/src/prefix/keys.rs`` and both sides read the same
fixture:

    nanorouter/tests/fixtures/prefix_vectors.json

Regenerate the fixture with:

    .venv/bin/python nanorouter/tests/fixtures/generate_prefix_vectors.py \
        > nanorouter/tests/fixtures/prefix_vectors.json
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from nanovllm.serving.prefix_cache import PrefixCacheKeyBuilder

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = REPO_ROOT / "nanorouter" / "tests" / "fixtures" / "prefix_vectors.json"


def load_fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_fixture_exists() -> None:
    assert FIXTURE_PATH.is_file(), f"missing shared fixture: {FIXTURE_PATH}"


def test_every_vector_matches_the_reference_builder() -> None:
    fixture = load_fixture()
    assert fixture["cases"], "fixture must contain at least one case"
    for case in fixture["cases"]:
        builder = PrefixCacheKeyBuilder(case["scope"], case["block_size"])
        assert builder.block_hashes(case["token_ids"]) == case["hashes"], case["name"]


def test_fixture_covers_three_blocks_and_a_partial_tail() -> None:
    cases = load_fixture()["cases"]
    three = next(case for case in cases if case["name"] == "three_full_blocks")
    assert len(three["hashes"]) == 3
    assert len(three["token_ids"]) == 3 * three["block_size"]
    assert any(
        len(case["token_ids"]) % case["block_size"] != 0 for case in cases
    ), "fixture must include a non-multiple prompt length"


def test_first_block_hash_from_first_principles() -> None:
    """Recompute h0 with hashlib to pin little-endian uint32 encoding."""
    three = next(
        case
        for case in load_fixture()["cases"]
        if case["name"] == "three_full_blocks"
    )
    scope = three["scope"].encode("utf-8")
    block = three["token_ids"][: three["block_size"]]
    block_bytes = b"".join(int(token).to_bytes(4, "little") for token in block)
    expected = hashlib.sha256(scope + b"\x00" + block_bytes).hexdigest()
    assert three["hashes"][0] == expected


def test_chained_hash_uses_raw_previous_digest() -> None:
    three = next(
        case
        for case in load_fixture()["cases"]
        if case["name"] == "three_full_blocks"
    )
    block_size = three["block_size"]
    tokens = three["token_ids"]
    second_block = tokens[block_size : 2 * block_size]
    block_bytes = b"".join(int(token).to_bytes(4, "little") for token in second_block)
    expected = hashlib.sha256(
        bytes.fromhex(three["hashes"][0]) + block_bytes
    ).hexdigest()
    assert three["hashes"][1] == expected


def test_object_key_namespaces_match() -> None:
    keys = load_fixture()["keys"]
    builder = PrefixCacheKeyBuilder(keys["scope"], keys["block_size"])
    assert builder.kv_key(keys["hash"]) == keys["kv_key"]
    assert builder.state_key(keys["hash"]) == keys["state_key"]
    assert keys["kv_key"].startswith("nano:kv:v1:")
    assert keys["state_key"].startswith("nano:state:v1:")
