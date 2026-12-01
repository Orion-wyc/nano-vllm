"""Worker-internal HTTP API used by nanorouter.

Workers never expose an OpenAI protocol; nanorouter is the only client. These
endpoints publish the KV layout contract (``nanovllm.serving.layout``) and a
token-in / token-out generation call that can stream over SSE.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import math
from collections.abc import AsyncIterator, Mapping
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from nanovllm.sampling_params import SamplingParams
from nanovllm.serving.kv_transfer_config import KVTransferConfig
from nanovllm.serving.layout import KVLayout


class SamplingBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_tokens: int = Field(default=64, gt=0)
    temperature: float = 1.0
    top_p: float = Field(default=1.0, gt=0, le=1)
    top_k: int = -1
    ignore_eos: bool = False
    stop: str | list[str] | None = None

    @field_validator("temperature")
    @classmethod
    def validate_temperature(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0:
            raise ValueError("temperature must be finite and non-negative")
        return value

    @field_validator("top_k")
    @classmethod
    def validate_top_k(cls, value: int) -> int:
        if value != -1 and value < 1:
            raise ValueError("top_k must be -1 or positive")
        return value


class PrefixMatchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resume_position: int = Field(default=0, ge=0)
    num_blocks: int = Field(default=0, ge=0)
    num_tokens: int = Field(default=0, ge=0)
    block_hashes: list[str] = Field(default_factory=list)
    state_key: str | None = None
    reason: str | None = None


class InternalGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)
    token_ids: list[int] = Field(min_length=1)
    sampling: SamplingBody = Field(default_factory=SamplingBody)
    prefix_match: PrefixMatchBody | None = None
    kv_transfer_params: dict[str, Any] | None = None
    stream: bool = False


class InternalInfo(BaseModel):
    status: str = "ok"
    ready: bool = True
    role: str
    model: str
    max_model_len: int | None = None
    kv_scope: str
    kv_block_size: int
    kv_has_state: bool
    kv_fingerprint: str
    kv_planes: int
    kv_plane_bytes: int
    kv_lookahead_tokens: int = 0
    kv_capabilities: dict[str, bool] = Field(default_factory=dict)


class InternalAbortRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)


def build_layout_from_engine(engine: Any, scope: str) -> KVLayout:
    """Build the KV layout from a live engine or async engine wrapper.

    ``engine`` may be an ``LLMEngine`` (``.model_runner.kv_cache``) or an
    ``AsyncLLMEngine`` that wraps one. Qwen3.5 recurrent state tensors are
    included when the model has allocated them.
    """
    model_runner = _resolve_model_runner(engine)
    if model_runner is None:
        raise ValueError("engine has no model_runner; cannot build the KV layout")
    kv_cache = getattr(model_runner, "kv_cache", None)
    if kv_cache is None:
        raise ValueError(
            "engine has no kv_cache; the model must allocate the KV cache "
            "before the worker can build its layout"
        )
    if not isinstance(kv_cache, torch.Tensor):
        raise TypeError(
            "engine.model_runner.kv_cache must be a torch.Tensor, got "
            f"{type(kv_cache).__name__}"
        )
    return KVLayout.from_tensors(
        kv_cache, _collect_state_tensors(model_runner), scope=scope
    )


def build_prefix_payload(prefix_match: PrefixMatchBody) -> dict[str, Any]:
    """Translate the router's prefix match into the engine prefix contract."""
    return {
        "num_blocks": prefix_match.num_blocks,
        "num_tokens": prefix_match.num_tokens,
        "state_key": prefix_match.state_key,
        "block_hashes": list(prefix_match.block_hashes),
    }


async def generate_events(
    engine_router: Any,
    token_ids: list[int],
    sampling_params: SamplingParams,
    *,
    request_id: str,
    stop: list[str] | None = None,
    kv_transfer_params: dict[str, Any] | None = None,
    prefix_match: PrefixMatchBody | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Adapter around the engine router used by the HTTP endpoint.

    Prefix-aware engines run ``prefill_with_prefix`` first and then hand the
    prefill result back through ``add_prefilled`` for decode. Everything else
    goes straight through ``generate``.
    """
    prefill = _find_prefill(engine_router) if prefix_match is not None else None
    if prefill is not None:
        async for event in _generate_from_prefix(
            engine_router,
            prefill,
            token_ids,
            sampling_params,
            request_id=request_id,
            stop=stop,
            kv_transfer_params=kv_transfer_params,
            prefix_match=prefix_match,
        ):
            yield event
        return

    generate = getattr(engine_router, "generate", None)
    if not callable(generate):
        raise TypeError(
            "engine router supports neither generate nor prefill_with_prefix"
        )
    kwargs = {"request_id": request_id, "stop": stop}
    if _accepts_keyword(generate, "kv_transfer_params"):
        kwargs["kv_transfer_params"] = kv_transfer_params
    async for event in generate(token_ids, sampling_params, **kwargs):
        yield event


def create_internal_app(
    engine_router: Any,
    *,
    model: str,
    role: str,
    layout: KVLayout,
    kv_config: KVTransferConfig | None,
    worker_id: str | None = None,
) -> FastAPI:
    if not isinstance(layout, KVLayout):
        raise TypeError(f"layout must be a KVLayout, got {type(layout).__name__}")
    if kv_config is not None and not isinstance(kv_config, KVTransferConfig):
        raise TypeError(
            "kv_config must be a KVTransferConfig or None, got "
            f"{type(kv_config).__name__}"
        )

    app = FastAPI(title="nano-vllm internal worker API")
    app.state.engine_router = engine_router
    app.state.model = model
    app.state.role = role
    app.state.layout = layout
    app.state.kv_config = kv_config
    app.state.worker_id = worker_id
    app.state.info = _build_info(engine_router, model, role, layout, kv_config)
    _register_routes(app)
    return app


def _register_routes(app: FastAPI) -> None:
    @app.get("/internal/health")
    async def internal_health():
        return {"status": "ok", "ready": True, "role": app.state.role}

    @app.get("/internal/info", response_model=InternalInfo)
    async def internal_info():
        return app.state.info

    @app.post("/internal/generate")
    async def internal_generate(req: InternalGenerateRequest):
        sampling_params = _sampling_params(req.sampling)
        stop = _normalize_stop(req.sampling.stop)
        events = generate_events(
            app.state.engine_router,
            list(req.token_ids),
            sampling_params,
            request_id=req.request_id,
            stop=stop,
            kv_transfer_params=req.kv_transfer_params,
            prefix_match=req.prefix_match,
        )
        if req.stream:
            return StreamingResponse(
                _sse_stream(events, req.request_id, req.kv_transfer_params),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        last_event: dict[str, Any] | None = None
        try:
            async for event in events:
                last_event = event
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        if last_event is None:
            raise HTTPException(status_code=500, detail="generation produced no output")
        return _internal_event(req.request_id, last_event, req.kv_transfer_params)

    @app.post("/internal/abort")
    async def internal_abort(req: InternalAbortRequest):
        abort = _find_abort(app.state.engine_router)
        if abort is None:
            raise HTTPException(
                status_code=501, detail="engine router does not support abort"
            )
        await _invoke(abort, req.request_id)
        return {"request_id": req.request_id}


async def _sse_stream(
    events: AsyncIterator[dict[str, Any]],
    request_id: str,
    kv_transfer_params: dict[str, Any] | None,
) -> AsyncIterator[str]:
    try:
        async for event in events:
            payload = _internal_event(request_id, event, kv_transfer_params)
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
    except Exception as exc:  # noqa: BLE001 - stream errors must reach the client
        error = {"error": {"message": str(exc), "type": "internal_error"}}
        yield f"data: {json.dumps(error, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


def _sampling_params(sampling: SamplingBody) -> SamplingParams:
    try:
        return SamplingParams(
            temperature=sampling.temperature,
            max_tokens=sampling.max_tokens,
            ignore_eos=sampling.ignore_eos,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _normalize_stop(stop: str | list[str] | None) -> list[str] | None:
    if stop is None:
        return None
    if isinstance(stop, str):
        return [stop] if stop else None
    stops = [item for item in stop if item]
    return stops or None


def _internal_event(
    request_id: str,
    event: Mapping[str, Any] | None,
    kv_transfer_params: dict[str, Any] | None,
) -> dict[str, Any]:
    event = event if isinstance(event, Mapping) else {}
    transfer = event.get("kv_transfer_params")
    if transfer is None:
        transfer = kv_transfer_params
    return {
        "request_id": event.get("request_id") or request_id,
        "token_ids": list(event.get("token_ids") or []),
        "text": event.get("text", ""),
        "delta_text": event.get("delta_text", ""),
        "finished": bool(event.get("finished", False)),
        "finish_reason": event.get("finish_reason"),
        "usage": _usage(event),
        "kv_transfer_params": transfer,
    }


def _usage(event: Mapping[str, Any]) -> dict[str, int]:
    usage = event.get("usage")
    if isinstance(usage, Mapping):
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(
            usage.get("total_tokens") or prompt_tokens + completion_tokens
        )
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }
    prompt_tokens = int(event.get("num_prompt_tokens") or 0)
    completion_tokens = int(event.get("num_generated_tokens") or 0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _build_info(
    engine_router: Any,
    model: str,
    role: str,
    layout: KVLayout,
    kv_config: KVTransferConfig | None,
) -> InternalInfo:
    return InternalInfo(
        status="ok",
        ready=True,
        role=role,
        model=model,
        max_model_len=_resolve_max_model_len(engine_router),
        kv_scope=layout.scope,
        kv_block_size=layout.block_size,
        kv_has_state=layout.num_state_slots > 0,
        kv_fingerprint=layout.fingerprint,
        kv_planes=layout.num_planes,
        kv_plane_bytes=layout.plane_bytes,
        kv_lookahead_tokens=(
            kv_config.prefix.lookahead_tokens if kv_config is not None else 0
        ),
        kv_capabilities=_capabilities(kv_config),
    )


def _capabilities(kv_config: KVTransferConfig | None) -> dict[str, bool]:
    if kv_config is None:
        return {"pool": False, "transfer_engine": False}
    return {"pool": bool(kv_config.pool.enabled), "transfer_engine": True}


def _resolve_max_model_len(engine_router: Any) -> int | None:
    for candidate in (
        engine_router,
        getattr(engine_router, "engine", None),
        getattr(getattr(engine_router, "engine", None), "engine", None),
    ):
        if candidate is None:
            continue
        value = getattr(getattr(candidate, "config", None), "max_model_len", None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _resolve_model_runner(engine: Any) -> Any:
    for candidate in (engine, getattr(engine, "engine", None)):
        runner = getattr(candidate, "model_runner", None)
        if runner is not None:
            return runner
    return None


def _collect_state_tensors(model_runner: Any) -> dict[str, torch.Tensor]:
    """Return Qwen3.5 recurrent state tensors keyed by layer and tensor name."""
    model = getattr(model_runner, "model", None)
    language_model = getattr(getattr(model, "model", None), "language_model", None)
    layers = getattr(language_model, "layers", None) or []
    tensors: dict[str, torch.Tensor] = {}
    for index, layer in enumerate(layers):
        if getattr(layer, "layer_type", None) != "linear_attention":
            continue
        attention = getattr(layer, "linear_attn", None)
        for attribute in ("conv_state", "recurrent_state"):
            tensor = getattr(attention, attribute, None)
            if isinstance(tensor, torch.Tensor):
                tensors[f"layer{index}.{attribute}"] = tensor
    return tensors


def _find_prefill(engine_router: Any) -> Any:
    for candidate in (engine_router, getattr(engine_router, "engine", None)):
        prefill = getattr(candidate, "prefill_with_prefix", None)
        if callable(prefill):
            return prefill
    return None


def _find_abort(engine_router: Any) -> Any:
    for candidate in (engine_router, getattr(engine_router, "engine", None)):
        for name in ("abort", "abort_request"):
            abort = getattr(candidate, name, None)
            if callable(abort):
                return abort
    return None


def _accepts_keyword(fn: Any, name: str) -> bool:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    for parameter in signature.parameters.values():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if parameter.name == name:
            return True
    return False


async def _invoke(fn: Any, *args: Any, **kwargs: Any) -> Any:
    if inspect.iscoroutinefunction(fn):
        return await fn(*args, **kwargs)
    result = await asyncio.to_thread(fn, *args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


async def _generate_from_prefix(
    engine_router: Any,
    prefill: Any,
    token_ids: list[int],
    sampling_params: SamplingParams,
    *,
    request_id: str,
    stop: list[str] | None,
    kv_transfer_params: dict[str, Any] | None,
    prefix_match: PrefixMatchBody,
) -> AsyncIterator[dict[str, Any]]:
    prefix = build_prefix_payload(prefix_match)
    kwargs = {}
    if _accepts_keyword(prefill, "request_id"):
        kwargs["request_id"] = request_id
    result = await _invoke(prefill, token_ids, sampling_params, prefix, **kwargs)

    add_prefilled = getattr(engine_router, "add_prefilled", None)
    stream = getattr(engine_router, "stream", None)
    if callable(add_prefilled) and callable(stream):
        await _invoke(add_prefilled, result, request_id, stop=stop)
        async for event in stream(request_id):
            yield event
        return

    yield _prefill_event(engine_router, result, request_id, kv_transfer_params)


def _prefill_event(
    engine_router: Any,
    result: Any,
    request_id: str,
    kv_transfer_params: dict[str, Any] | None,
) -> dict[str, Any]:
    result = result if isinstance(result, Mapping) else {}
    all_tokens = list(result.get("token_ids") or [])
    num_prompt_tokens = int(result.get("num_prompt_tokens") or 0)
    completion = all_tokens[num_prompt_tokens:]
    text = _decode_text(engine_router, completion)
    transfer = result.get("kv_transfer_params")
    if transfer is None:
        transfer = kv_transfer_params
    return {
        "request_id": request_id,
        "token_ids": completion,
        "text": text,
        "delta_text": text,
        "finished": True,
        "finish_reason": result.get("finish_reason") or "length",
        "num_prompt_tokens": num_prompt_tokens or len(all_tokens),
        "num_generated_tokens": len(completion),
        "kv_transfer_params": transfer,
    }


def _decode_text(engine_router: Any, token_ids: list[int]) -> str:
    tokenizer = getattr(engine_router, "tokenizer", None)
    if tokenizer is None:
        tokenizer = getattr(getattr(engine_router, "engine", None), "tokenizer", None)
    if tokenizer is None:
        return ""
    try:
        return tokenizer.decode(
            token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
    except Exception:  # noqa: BLE001 - decoding is best effort
        return ""
