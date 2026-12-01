"""Run a nano-vllm worker that only exposes the nanorouter internal API.

The worker loads a model through ``AsyncLLMEngine``, derives the KV layout from
the live ``model_runner.kv_cache`` and serves ``/internal/health``,
``/internal/info``, ``/internal/generate`` and ``/internal/abort``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path

from nanovllm.serving.internal_api import build_layout_from_engine, create_internal_app
from nanovllm.serving.kv_transfer_config import (
    ENV_CONFIG,
    ENV_CONFIG_PATH,
    KVTransferConfig,
)
from nanovllm.serving.prefix_cache import compute_scope

LOG = logging.getLogger("nano-internal-worker")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="nano-vllm worker for the nanorouter internal API"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--role",
        default="regular",
        choices=("regular", "prefill", "decode"),
        help="Worker role reported through /internal/info",
    )
    parser.add_argument(
        "--kv-transfer-config",
        dest="kv_transfer_config",
        default=None,
        help=(
            "Path to a kv_transfer_config.json or an inline JSON object; "
            f"falls back to {ENV_CONFIG} / {ENV_CONFIG_PATH}"
        ),
    )
    parser.add_argument("--tokenizer", default=None, help="Tokenizer path override")
    parser.add_argument("--worker-id", default=None)
    parser.add_argument("--kv-scope", default=None, help="Override the KV object scope")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)
    if args.worker_id is None:
        args.worker_id = f"{args.role}-{args.port}"
    args.kv_config = load_kv_config(args.kv_transfer_config)
    return args


def load_kv_config(value: str | None) -> KVTransferConfig:
    if value:
        path = Path(value).expanduser()
        if path.is_file():
            text = path.read_text(encoding="utf-8")
        else:
            text = value
        return KVTransferConfig.from_dict(json.loads(text))
    if os.environ.get(ENV_CONFIG) or os.environ.get(ENV_CONFIG_PATH):
        return KVTransferConfig.from_env()
    LOG.warning(
        "no KV transfer config supplied; serving with pooling disabled"
    )
    return KVTransferConfig.from_dict({})


async def serve(args: argparse.Namespace) -> None:
    import uvicorn

    from nanovllm.serving.async_engine import AsyncLLMEngine

    engine = AsyncLLMEngine(
        args.model,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    try:
        if args.tokenizer:
            from transformers import AutoTokenizer

            engine.engine.tokenizer = AutoTokenizer.from_pretrained(
                args.tokenizer, use_fast=True
            )
            engine.engine.config.eos = engine.engine.tokenizer.eos_token_id

        if args.kv_scope:
            layout = build_layout_from_engine(engine.engine, args.kv_scope)
        else:
            probe = build_layout_from_engine(engine.engine, "pending")
            dtype = str(engine.engine.model_runner.kv_cache.dtype)
            scope = compute_scope(
                args.model,
                dtype,
                probe.block_size,
                probe.num_kv_layers,
                probe.num_kv_heads,
                probe.head_dim,
            )
            layout = build_layout_from_engine(engine.engine, scope)

        app = create_internal_app(
            engine,
            model=args.model,
            role=args.role,
            layout=layout,
            kv_config=args.kv_config,
            worker_id=args.worker_id,
        )
        config = uvicorn.Config(
            app, host=args.host, port=args.port, log_level=args.log_level
        )
        server = uvicorn.Server(config)
        LOG.info(
            "serving %s role=%s worker_id=%s scope=%s block=%d planes=%d",
            args.model,
            args.role,
            args.worker_id,
            layout.scope,
            layout.block_size,
            layout.num_planes,
        )
        await server.serve()
    finally:
        await engine.shutdown()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level.upper())
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
