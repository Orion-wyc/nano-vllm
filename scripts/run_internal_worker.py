"""Run a nano-vllm worker that only exposes the nanorouter internal API.

Regular workers serve the request stream through ``AsyncLLMEngine``.  When a
``kv-transfer-config`` is supplied and the role is ``prefill`` or ``decode``,
the worker instead drives an ``LLMEngine`` through
:class:`~nanovllm.serving.worker_runtime.WorkerRuntime`, which adds KV pooling,
transfer-engine handoff and the decode-side pull.

Importing this module and running ``--help`` never touches Mooncake: the
transfer engine and pool client are created lazily inside the runtime.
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

# kv_role values map onto the two stages that need the runtime.
KV_ROLE_STAGES = {"kv_producer": "prefill", "kv_consumer": "decode"}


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
        help=(
            "Worker role reported through /internal/info. prefill and decode "
            "use the KV transfer runtime when a kv-transfer-config is present"
        ),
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
    parser.add_argument("--device-id", type=int, default=0, help="NPU device index")
    parser.add_argument("--worker-id", default=None)
    parser.add_argument("--kv-scope", default=None, help="Override the KV object scope")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--enforce-eager", dest="enforce_eager", action="store_true", default=True)
    parser.add_argument("--no-enforce-eager", dest="enforce_eager", action="store_false")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)
    args.kv_config_supplied = bool(
        args.kv_transfer_config
        or os.environ.get(ENV_CONFIG)
        or os.environ.get(ENV_CONFIG_PATH)
    )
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


def uses_kv_runtime(args: argparse.Namespace) -> bool:
    """True when the worker needs the pool/transfer runtime."""
    return args.role in ("prefill", "decode") and args.kv_config_supplied


def resolve_stage_role(args: argparse.Namespace) -> str:
    """Validate ``--role`` against ``kv_role`` for a runtime worker."""
    configured = KV_ROLE_STAGES.get(args.kv_config.kv_role)
    if configured is None:
        raise SystemExit(f"unsupported kv_role {args.kv_config.kv_role!r}")
    if args.role != configured:
        raise SystemExit(
            f"--role {args.role!r} does not match kv_role "
            f"{args.kv_config.kv_role!r} (expected {configured!r})"
        )
    return configured


def _resolve_layout(engine, args: argparse.Namespace):
    if args.kv_scope:
        return build_layout_from_engine(engine, args.kv_scope)
    probe = build_layout_from_engine(engine, "pending")
    dtype = str(engine.model_runner.kv_cache.dtype)
    scope = compute_scope(
        args.model,
        dtype,
        probe.block_size,
        probe.num_kv_layers,
        probe.num_kv_heads,
        probe.head_dim,
    )
    return build_layout_from_engine(engine, scope)


def _load_mooncake_config():
    from nanovllm.serving.worker_runtime import ENV_MOONCAKE_CONFIG, MooncakeConfig

    if not os.environ.get(ENV_MOONCAKE_CONFIG, "").strip():
        LOG.warning(
            "%s is not set; the transfer engine will fail on first use",
            ENV_MOONCAKE_CONFIG,
        )
        return None
    return MooncakeConfig.from_env()


async def serve(args: argparse.Namespace) -> None:
    import uvicorn

    if uses_kv_runtime(args):
        await serve_kv_runtime(args, uvicorn)
        return
    await serve_regular(args, uvicorn)


async def serve_regular(args: argparse.Namespace, uvicorn) -> None:
    from nanovllm.serving.async_engine import AsyncLLMEngine

    engine = AsyncLLMEngine(
        args.model,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        device_id=args.device_id,
        enforce_eager=args.enforce_eager,
    )
    try:
        _apply_tokenizer_override(engine.engine, args)
        layout = _resolve_layout(engine.engine, args)
        app = create_internal_app(
            engine,
            model=args.model,
            role=args.role,
            layout=layout,
            kv_config=args.kv_config,
            worker_id=args.worker_id,
        )
        await _run_server(app, args, uvicorn, layout)
    finally:
        await engine.shutdown()


async def serve_kv_runtime(args: argparse.Namespace, uvicorn) -> None:
    from nanovllm.engine.llm_engine import LLMEngine
    from nanovllm.serving.worker_runtime import WorkerRuntime

    role = resolve_stage_role(args)
    engine = LLMEngine(
        args.model,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        device_id=args.device_id,
        enforce_eager=args.enforce_eager,
    )
    runtime = None
    try:
        _apply_tokenizer_override(engine, args)
        layout = _resolve_layout(engine, args)
        runtime = WorkerRuntime(
            engine,
            args.kv_config,
            mooncake=_load_mooncake_config(),
            layout=layout,
            engine_id=args.worker_id,
        )
        app = create_internal_app(
            runtime,
            model=args.model,
            role=role,
            layout=layout,
            kv_config=args.kv_config,
            worker_id=args.worker_id,
        )
        runtime.ensure_transfer_ready()
        maintenance = asyncio.create_task(_maintenance_loop(runtime))
        LOG.info(
            "kv runtime role=%s kv_role=%s pool=%s",
            role,
            args.kv_config.kv_role,
            args.kv_config.pool.enabled,
        )
        try:
            await _run_server(app, args, uvicorn, layout)
        finally:
            maintenance.cancel()
            await asyncio.gather(maintenance, return_exceptions=True)
    finally:
        if runtime is not None:
            runtime.close()
        engine.exit()


async def _maintenance_loop(runtime, interval: float = 0.2) -> None:
    """Drain pool put completions and TE notifies while the worker is idle."""
    while True:
        try:
            await asyncio.to_thread(runtime.maintain)
        except asyncio.CancelledError:
            raise
        except Exception:
            LOG.warning("worker maintenance iteration failed", exc_info=True)
        await asyncio.sleep(interval)


def _apply_tokenizer_override(engine, args: argparse.Namespace) -> None:
    if not args.tokenizer:
        return
    from transformers import AutoTokenizer

    engine.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    engine.config.eos = engine.tokenizer.eos_token_id


async def _run_server(app, args: argparse.Namespace, uvicorn, layout) -> None:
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


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level.upper())
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
