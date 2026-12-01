"""Check whether the keys for one prompt exist in the Mooncake Store.

Usage::

    python scripts/inspect_pool_keys.py --config mooncake.json \
        --scope v1-... --block-size 256 --tokens-json request.json

The request JSON may carry the tokens under ``prompt`` (a list) or
``token_ids``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from nanovllm.serving.kv_pool import MooncakePoolClient
from nanovllm.serving.prefix_cache import PrefixCacheKeyBuilder


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.environ.get("MOONCAKE_CONFIG_PATH"))
    parser.add_argument("--scope", required=True)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--tokens-json", required=True)
    parser.add_argument("--local-hostname", default="127.0.0.9")
    args = parser.parse_args()
    if not args.config:
        print("--config or MOONCAKE_CONFIG_PATH is required", file=sys.stderr)
        return 2

    with open(args.config, encoding="utf-8") as handle:
        raw = json.load(handle)
    with open(args.tokens_json, encoding="utf-8") as handle:
        payload = json.load(handle)
    tokens = payload.get("prompt") or payload.get("token_ids")
    if not isinstance(tokens, list):
        raise SystemExit("request JSON has no token list")

    builder = PrefixCacheKeyBuilder(args.scope, args.block_size)
    hashes = builder.block_hashes(tokens)
    kv_keys = [builder.kv_key(value) for value in hashes]
    state_keys = [builder.state_key(value) for value in hashes]

    client = MooncakePoolClient(
        {
            "local_hostname": args.local_hostname,
            "metadata": raw.get("metadata_server", "P2PHANDSHAKE"),
            "master": raw["master_server_address"],
            "protocol": raw.get("protocol", "tcp"),
            "global_segment_size": 64 << 20,
            "local_buffer_size": 16 << 20,
            "tenant": raw.get("tenant_id", "default"),
            "max_batch_keys": 256,
        }
    )
    client.setup()
    try:
        print("tokens", len(tokens), "blocks", len(hashes))
        print("hashes", hashes)
        print("kv", client.exists(kv_keys))
        print("state", client.exists(state_keys))
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
