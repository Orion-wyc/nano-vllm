"""Engine-side wiring for KV pooling and P/D transfer.

:class:`WorkerRuntime` connects the pieces that live above the model runner:

* the KV layout and the chained prefix key builder,
* the Mooncake pool client, its put worker and the put coordinator,
* the process-wide transfer engine, the live KV registry and the P/D
  transfer helpers.

It also owns the request-level flows the worker CLI needs:

* pool load: fetch a matching prefix into freshly allocated local blocks and
  hand those blocks to ``LLMEngine.prefill_with_prefix``;
* pool put: upload the complete blocks of a finished prefill in the
  background while their blocks stay pinned;
* TE prefill: keep the prefill blocks alive, publish a
  :class:`~nanovllm.serving.pd_handoff.PDHandoff` and release the blocks when
  Decode notifies or the notify deadline passes;
* TE decode: validate the fingerprint, pull the remote KV/state into local
  blocks and resume decoding.

Every external dependency can be injected, so tests never need Mooncake, a
real model or a live master.  Mooncake objects are created lazily: importing
this module and building a runtime without a pool never touches the wheel.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from nanovllm.sampling_params import SamplingParams
from nanovllm.serving.internal_api import build_layout_from_engine
from nanovllm.serving.kv_pool import GetItem, MooncakePoolClient, PutItem
from nanovllm.serving.kv_pool_worker import (
    KVPoolWorker,
    PoolPutTask,
)
from nanovllm.serving.kv_registry import LiveKVRegistry, merge_registration_segments
from nanovllm.serving.kv_transfer_config import (
    STORE_CONNECTOR,
    KVTransferConfig,
)
from nanovllm.serving.layout import KVLayout
from nanovllm.serving.pd_handoff import PDHandoff
from nanovllm.serving.pool_coordinator import KVPoolCoordinator
from nanovllm.serving.prefix_cache import PrefixCacheKeyBuilder
from nanovllm.serving.te_worker import DecodeTransfer, PrefillTransfer
from nanovllm.serving.transfer_engine import get_transfer_engine

LOGGER = logging.getLogger(__name__)

ENV_MOONCAKE_CONFIG = "MOONCAKE_CONFIG_PATH"

PRODUCER = "kv_producer"
CONSUMER = "kv_consumer"

_SIZE_SUFFIXES = {
    "b": 1,
    "k": 1024,
    "kb": 1024,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1024**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1024**3,
    "gib": 1024**3,
}


def _size_bytes(value: Any, name: str) -> int:
    """Accept an integer byte count or a ``"64MB"`` / ``"1GB"`` string."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a size, got bool")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}")
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        split = len(text)
        while split and not text[split - 1].isdigit():
            split -= 1
        number, suffix = text[:split], text[split:].strip()
        if not number:
            raise ValueError(f"{name} must be a size, got {value!r}")
        try:
            base = float(number)
        except ValueError as exc:
            raise ValueError(f"{name} must be a size, got {value!r}") from exc
        if not suffix:
            multiplier = 1
        elif suffix not in _SIZE_SUFFIXES:
            raise ValueError(f"{name} has an unknown size suffix {suffix!r}")
        else:
            multiplier = _SIZE_SUFFIXES[suffix]
        return int(base * multiplier)
    raise TypeError(f"{name} must be an integer or a size string")


@dataclass(frozen=True)
class MooncakeConfig:
    """Subset of ``mooncake.json`` the worker needs.

    The same file is shared by the router and every worker; only these fields
    are consumed here.
    """

    local_hostname: str = "127.0.0.1"
    metadata_server: str = "P2PHANDSHAKE"
    global_segment_size: int = 1024**3
    local_buffer_size: int = 256 * 1024**2
    protocol: str = "tcp"
    device_name: str = ""
    master_server_address: str = "127.0.0.1:50051"
    tenant_id: str = "default"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MooncakeConfig:
        if not isinstance(data, Mapping):
            raise TypeError("mooncake config must be a JSON object")
        defaults = cls()
        return cls(
            local_hostname=str(data.get("local_hostname", defaults.local_hostname)),
            metadata_server=str(
                data.get("metadata_server", defaults.metadata_server)
            ),
            global_segment_size=_size_bytes(
                data.get("global_segment_size", defaults.global_segment_size),
                "global_segment_size",
            ),
            local_buffer_size=_size_bytes(
                data.get("local_buffer_size", defaults.local_buffer_size),
                "local_buffer_size",
            ),
            protocol=str(data.get("protocol", defaults.protocol)),
            device_name=str(data.get("device_name", defaults.device_name)),
            master_server_address=str(
                data.get("master_server_address", defaults.master_server_address)
            ),
            tenant_id=str(data.get("tenant_id", defaults.tenant_id)),
        )

    @classmethod
    def from_env(
        cls, environ: Mapping[str, str] | None = None
    ) -> MooncakeConfig:
        env = os.environ if environ is None else environ
        path = env.get(ENV_MOONCAKE_CONFIG, "")
        if not path.strip():
            raise ValueError(
                f"{ENV_MOONCAKE_CONFIG} is not set; the worker needs it to "
                "reach the Mooncake master"
            )
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except OSError as exc:
            raise ValueError(
                f"cannot read {ENV_MOONCAKE_CONFIG} file {path!r}: {exc}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in {path!r}: {exc}") from exc
        return cls.from_dict(data)

    def pool_config(self, kv_config: KVTransferConfig) -> dict[str, Any]:
        """Return the mapping :class:`MooncakePoolClient` expects."""
        return {
            "local_hostname": self.local_hostname,
            "metadata": self.metadata_server,
            "master": self.master_server_address,
            "protocol": self.protocol,
            "global_segment_size": self.global_segment_size,
            "local_buffer_size": self.local_buffer_size,
            "tenant": self.tenant_id,
            "rdma_devices": self.device_name,
            "max_batch_keys": kv_config.pool.max_batch_keys,
        }


def _field(source: Any, name: str, default: Any = None) -> Any:
    if source is None:
        return default
    if isinstance(source, Mapping):
        return source.get(name, default)
    return getattr(source, name, default)


def _locked(method: Callable[..., Any]) -> Callable[..., Any]:
    """Run a runtime method under the engine lock."""

    @functools.wraps(method)
    def wrapper(self: WorkerRuntime, *args: Any, **kwargs: Any) -> Any:
        with self._engine_lock:
            return method(self, *args, **kwargs)

    return wrapper


def _collect_state_tensors(model_runner: Any) -> dict[str, torch.Tensor]:
    """Return Qwen3.5 recurrent state tensors keyed by layer and name."""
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


class WorkerRuntime:
    """Drive an ``LLMEngine`` with pooling and transfer-engine support."""

    def __init__(
        self,
        engine: Any,
        kv_config: KVTransferConfig | None = None,
        mooncake: MooncakeConfig | Mapping[str, Any] | None = None,
        *,
        layout: KVLayout | None = None,
        scope: str | None = None,
        pool_client: Any | None = None,
        pool_worker: Any | None = None,
        coordinator: KVPoolCoordinator | None = None,
        te: Any | None = None,
        block_manager: Any | None = None,
        engine_id: str | None = None,
        notify_timeout_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        device: int | None = None,
    ):
        if not callable(clock):
            raise TypeError("clock must be callable")
        self.engine = engine
        self.kv_config = kv_config or KVTransferConfig.from_dict({})
        self.role = self.kv_config.kv_role
        self.mooncake = self._normalize_mooncake(mooncake)
        self.clock = clock
        self.engine_id = engine_id or f"nano-{uuid.uuid4().hex[:8]}"

        if layout is None:
            layout = build_layout_from_engine(engine, scope or "nanovllm")
        if not isinstance(layout, KVLayout):
            raise TypeError("layout must be a KVLayout")
        self.layout = layout
        self.prefix = PrefixCacheKeyBuilder(layout.scope, layout.block_size)

        scheduler = getattr(engine, "scheduler", None)
        self.block_manager = block_manager or getattr(
            scheduler, "block_manager", None
        )
        if self.block_manager is None:
            raise ValueError("engine has no block_manager; pass one explicitly")

        self.pool_enabled = bool(
            self.kv_config.pool.enabled
            and self.kv_config.kv_connector == STORE_CONNECTOR
        )
        self._owns_pool_client = False
        if self.pool_enabled:
            self.pool_client = pool_client or self._create_pool_client()
            self._owns_pool_client = pool_client is None
            self._setup_pool_client()
            self.pool_worker = pool_worker or KVPoolWorker(
                self.pool_client,
                queue_size=self.kv_config.transfer.queue_size,
                device=device,
            )
        else:
            self.pool_client = pool_client
            self.pool_worker = pool_worker

        self.coordinator = coordinator or KVPoolCoordinator(
            self.block_manager,
            pin_callback=self._pin_sequence,
            unpin_callback=self._unpin_sequence,
            on_put_complete=self._on_put_complete,
        )

        self.te = te
        self.registry: LiveKVRegistry | None = None
        self.prefill_transfer: PrefillTransfer | None = None
        self.decode_transfer: DecodeTransfer | None = None

        self._notify_timeout_s = (
            float(self.kv_config.transfer.notify_timeout_s)
            if notify_timeout_s is None
            else float(notify_timeout_s)
        )
        self._holds: dict[int, set[str]] = {}
        self._pinned_by_sequence: dict[int, list[tuple[int, ...]]] = {}
        self._te_seq_by_blocks: dict[tuple[int, ...], int] = {}
        self._requests: dict[str, int] = {}
        self._state_snapshots = str(self.kv_config.prefix.state_snapshots)
        self._snapshot_slots: dict[str, list[int]] = {}
        # Last observed completion tokens per sequence. Several HTTP handlers
        # share one engine step; a handler that did not issue the step can
        # still report the newest update instead of ending the stream early.
        self._last_updates: dict[int, tuple[list[int], bool]] = {}
        # Serializes every engine, scheduler and block-manager touch. Prefill
        # and decode run in the HTTP thread pool, and the maintenance loop
        # drains completions from its own thread.
        self._engine_lock = threading.RLock()
        self._closed = False

    # ------------------------------------------------------------------
    # construction helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_mooncake(
        mooncake: MooncakeConfig | Mapping[str, Any] | None,
    ) -> MooncakeConfig | None:
        if mooncake is None:
            return None
        if isinstance(mooncake, MooncakeConfig):
            return mooncake
        if isinstance(mooncake, Mapping):
            return MooncakeConfig.from_dict(mooncake)
        raise TypeError("mooncake must be a MooncakeConfig or a mapping")

    def _create_pool_client(self) -> MooncakePoolClient:
        mooncake = self.mooncake
        if mooncake is None:
            mooncake = MooncakeConfig.from_env()
            self.mooncake = mooncake
        return MooncakePoolClient(mooncake.pool_config(self.kv_config))

    def _setup_pool_client(self) -> None:
        setup = getattr(self.pool_client, "setup", None)
        if callable(setup):
            setup()
        register = getattr(self.pool_client, "register_buffers", None)
        if callable(register):
            segments = self._registration_segments()
            if segments:
                register(segments)

    def _registration_segments(self) -> tuple[tuple[int, int], ...]:
        kv_cache = self._kv_cache()
        if not isinstance(kv_cache, torch.Tensor):
            return ()
        # Register the whole KV tensor once: Ascend HIXL needs the allocation
        # base, and per-plane offsets are not guaranteed to be aligned.
        raw = [(int(kv_cache.data_ptr()), int(kv_cache.nbytes))]
        for tensor in self._state_tensors().values():
            raw.append((int(tensor.data_ptr()), int(tensor.nbytes)))
        return merge_registration_segments(raw)

    def _kv_cache(self) -> Any:
        runner = getattr(self.engine, "model_runner", None)
        return getattr(runner, "kv_cache", None)

    def _state_tensors(self) -> dict[str, torch.Tensor]:
        runner = getattr(self.engine, "model_runner", None)
        return _collect_state_tensors(runner)

    def _kv_base(self) -> int:
        data_ptr = getattr(self._kv_cache(), "data_ptr", None)
        if not callable(data_ptr):
            raise TypeError(
                "engine has no kv_cache tensor; the worker cannot address "
                "pool objects or transfer ranges"
            )
        return int(data_ptr())

    def _state_bases(self) -> list[int]:
        if self.registry is not None:
            return list(self.registry.state_bases)
        tensors = self._state_tensors()
        return [
            int(tensors[spec.name].data_ptr())
            for spec in self.layout.state_specs
            if spec.name in tensors
        ]

    def _block_segments(self, block_id: int) -> tuple[tuple[int, int], ...]:
        if self.registry is not None:
            return self.registry.block_segments(block_id)
        return self.layout.block_segments(block_id, self._kv_base())

    def _state_segments(self, state_slot: int) -> tuple[tuple[int, int], ...]:
        return self.layout.state_segments(state_slot, self._state_bases())

    def _ensure_te(self) -> Any:
        if self.te is not None:
            return self.te
        mooncake = self.mooncake
        if mooncake is None:
            mooncake = MooncakeConfig.from_env()
            self.mooncake = mooncake
        self.te = get_transfer_engine(
            mooncake.local_hostname,
            mooncake.device_name,
            mooncake.metadata_server,
            mooncake.protocol,
        )
        return self.te

    def ensure_transfer_ready(self) -> None:
        """Build the TE registry and transfer helpers on first use."""
        if self.registry is not None:
            return
        te = self._ensure_te()
        kv_cache = self._kv_cache()
        data_ptr = getattr(kv_cache, "data_ptr", None)
        if not callable(data_ptr):
            raise TypeError(
                "engine has no kv_cache tensor; cannot register KV memory "
                "with the transfer engine"
            )
        state_tensors = self._state_tensors()
        self.registry = LiveKVRegistry(
            self.layout,
            te,
            kv_cache,
            state_tensors,
            self.engine_id,
            rank=0,
        )
        block_manager = self.block_manager
        self.prefill_transfer = PrefillTransfer(
            te,
            self.layout,
            self.registry,
            pin_blocks=self._pin_te_blocks,
            unpin_blocks=self._unpin_te_blocks,
            notify_timeout_s=self._notify_timeout_s,
            clock=self.clock,
        )
        self.decode_transfer = DecodeTransfer(
            te,
            self.layout,
            allocate_blocks=block_manager.allocate_blocks,
            allocate_state=block_manager.allocate_state_slot,
            release_blocks=block_manager.deallocate_blocks,
            release_state=block_manager.deallocate_state_slot,
            local_planes_base=self.registry.plane_bases,
            local_state_bases=self.registry.state_bases,
        )

    # ------------------------------------------------------------------
    # block pinning and hold bookkeeping
    # ------------------------------------------------------------------
    def _pin_sequence(self, seq: Any) -> None:
        block_ids = tuple(int(block_id) for block_id in seq.block_table)
        if not block_ids:
            return
        self.block_manager.pin_blocks(block_ids)
        self._pinned_by_sequence.setdefault(int(seq.seq_id), []).append(block_ids)

    def _unpin_sequence(self, seq: Any) -> None:
        pins = self._pinned_by_sequence.get(int(seq.seq_id))
        if not pins:
            return
        block_ids = pins.pop()
        if not pins:
            self._pinned_by_sequence.pop(int(seq.seq_id), None)
        if block_ids:
            self.block_manager.unpin_blocks(block_ids)

    def _pin_te_blocks(self, block_ids: Sequence[int]) -> None:
        self.block_manager.pin_blocks(tuple(block_ids))

    def _unpin_te_blocks(self, block_ids: Sequence[int]) -> None:
        block_ids = tuple(int(block_id) for block_id in block_ids)
        self.block_manager.unpin_blocks(block_ids)
        seq_id = self._te_seq_by_blocks.pop(block_ids, None)
        if seq_id is not None:
            self._release_hold(seq_id, "transfer")

    def _retain_hold(self, seq_id: int, reason: str) -> None:
        self._holds.setdefault(int(seq_id), set()).add(reason)

    def _release_hold(self, seq_id: int, reason: str) -> bool:
        reasons = self._holds.get(int(seq_id))
        if not reasons or reason not in reasons:
            return False
        reasons.discard(reason)
        if reasons:
            return False
        self._holds.pop(int(seq_id), None)
        release = getattr(self.engine, "release_held", None)
        if callable(release):
            release(int(seq_id))
        return True

    def pending_holds(self, seq_id: int) -> set[str]:
        return set(self._holds.get(int(seq_id), ()))

    def _on_put_complete(self, completion: Any) -> None:
        task = getattr(completion, "task", None)
        seq_id = getattr(task, "seq_id", None)
        if seq_id is None:
            return
        task_id = getattr(task, "task_id", None)
        for slot in self._snapshot_slots.pop(task_id, []):
            try:
                self.block_manager.deallocate_state_slot(slot)
            except (ValueError, TypeError):
                LOGGER.debug("snapshot slot %d was already released", slot)
        LOGGER.info(
            "KV pool put complete: seq=%s success=%s",
            seq_id,
            getattr(completion, "success", None),
        )
        self._release_hold(int(seq_id), "pool")

    # ------------------------------------------------------------------
    # pool client surface (also the KVPoolCoordinator connector)
    # ------------------------------------------------------------------
    def submit_put_task(self, task: PoolPutTask) -> bool:
        if self.pool_worker is None:
            return False
        return bool(self.pool_worker.submit_put_task(task))

    def get_put_finished(self) -> list[Any]:
        if self.pool_worker is None:
            return []
        return list(self.pool_worker.get_put_finished())

    def poll_puts(self) -> list[Any]:
        if self.coordinator is None:
            return []
        return self.coordinator.poll_puts()

    @_locked
    def maintain(self, now: float | None = None) -> list[str]:
        """Drain pool put completions and TE notifies (background hook)."""
        self.poll_puts()
        return self.poll_notifies(now)

    def build_put_task(self, seq: Any) -> PoolPutTask | None:
        """Turn a prefilled sequence into one multi-segment pool put."""
        if not self.pool_enabled or self.pool_client is None:
            return None
        prompt = list(getattr(seq, "prompt_token_ids", None) or [])
        if not prompt:
            prompt = list(seq.token_ids)[: getattr(seq, "num_prompt_tokens", len(seq.token_ids))]
        num_complete = len(prompt) // self.layout.block_size
        if num_complete <= 0:
            return None
        block_ids = [int(block_id) for block_id in seq.block_table[:num_complete]]
        if len(block_ids) != num_complete:
            return None
        hashes = self.prefix.block_hashes(prompt)[:num_complete]
        LOGGER.info("KV pool put hashes: %s", hashes)
        items = [
            PutItem(self.prefix.kv_key(prefix_hash), self._block_segments(block_id))
            for prefix_hash, block_id in zip(hashes, block_ids)
        ]
        state_item = self._build_state_put_item(seq, hashes)
        if state_item is not None:
            items.append(state_item)
        request_id = str(getattr(seq, "request_id", None) or seq.seq_id)
        return PoolPutTask(request_id, tuple(items), seq_id=int(seq.seq_id))

    def _build_state_put_item(
        self, seq: Any, hashes: list[str]
    ) -> PutItem | None:
        if self._state_snapshots in ("none", "block"):
            return None
        state_slot = int(getattr(seq, "state_slot", -1))
        if state_slot < 0 or self.layout.num_state_slots <= 0:
            return None
        if not hashes or not self.layout.state_specs:
            return None
        bases = self._state_bases()
        if len(bases) != len(self.layout.state_specs):
            return None
        return PutItem(
            self.prefix.state_key(hashes[-1]),
            self._state_segments(state_slot),
        )

    # ------------------------------------------------------------------
    # pool prefix load
    # ------------------------------------------------------------------
    def load_prefix_blocks(
        self, token_ids: Sequence[int], prefix_match: Any
    ) -> dict[str, Any] | None:
        """Fetch a matching prefix from the pool.

        Returns a payload with ``prefix_block_ids`` on success, or ``None``
        when pooling is off, the request has no usable match, the get misses
        or local allocation fails.  Callers then run a full prefill.
        """
        if not self.pool_enabled or self.pool_client is None:
            return None
        if prefix_match is None:
            return None
        token_ids = list(token_ids)
        block_size = self.layout.block_size
        hashes = [str(value) for value in _field(prefix_match, "block_hashes", []) or []]
        num_blocks = int(_field(prefix_match, "num_blocks", len(hashes)) or 0)
        num_blocks = min(num_blocks, len(hashes))
        if num_blocks <= 0:
            return None
        # Leave at least one prompt token to sample the first completion token.
        num_blocks = min(num_blocks, max(0, (len(token_ids) - 1) // block_size))
        if num_blocks <= 0:
            return None
        hashes = hashes[:num_blocks]

        try:
            block_ids = self.block_manager.allocate_blocks(num_blocks)
        except (ValueError, TypeError) as exc:
            LOGGER.info("KV pool load skipped: %s", exc)
            return None

        state_slot = -1
        items: list[GetItem] = []
        try:
            for prefix_hash, block_id in zip(hashes, block_ids):
                items.append(
                    GetItem(
                        self.prefix.kv_key(prefix_hash),
                        self._block_segments(block_id),
                    )
                )
            state_key = _field(prefix_match, "state_key")
            if state_key and self.layout.num_state_slots > 0 and self.layout.state_specs:
                bases = self._state_bases()
                if len(bases) == len(self.layout.state_specs):
                    state_slot = self.block_manager.allocate_state_slot()
                    items.append(
                        GetItem(str(state_key), self._state_segments(state_slot))
                    )
            flags = self.pool_client.get(items)
        except Exception:
            LOGGER.warning("KV pool load failed, falling back to prefill", exc_info=True)
            flags = []

        success = len(flags) == len(items) and all(bool(flag) for flag in flags)
        if not success:
            LOGGER.info(
                "KV pool miss: blocks=%d state=%s flags=%s",
                num_blocks,
                state_slot >= 0,
                flags,
            )
            self.block_manager.deallocate_blocks(block_ids)
            if state_slot >= 0:
                self.block_manager.deallocate_state_slot(state_slot)
            return None
        LOGGER.info(
            "KV pool hit: blocks=%d tokens=%d state=%s",
            num_blocks,
            num_blocks * block_size,
            state_slot >= 0,
        )
        return {
            "num_blocks": num_blocks,
            "num_tokens": num_blocks * block_size,
            "block_hashes": hashes,
            "state_key": _field(prefix_match, "state_key"),
            "prefix_block_ids": block_ids,
            "state_slot": state_slot,
        }

    # ------------------------------------------------------------------
    # prefill
    # ------------------------------------------------------------------
    @_locked
    def prefill(
        self,
        token_ids: Sequence[int],
        sampling_params: SamplingParams,
        *,
        prefix_match: Any = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Run one prefill with optional pool load and pool/TE handoff."""
        request_id = request_id or f"req-{uuid.uuid4().hex}"
        token_ids = list(token_ids)
        self.maintain()
        # Validate before allocating anything for a pool load, so a rejected
        # request never leaves blocks or a state slot behind.
        validate = getattr(self.engine, "_validate_request", None)
        if callable(validate):
            validate(token_ids, sampling_params)

        payload = self.load_prefix_blocks(token_ids, prefix_match)
        snapshots: list[tuple[str, int, int]] = []
        capture = self._snapshot_callback(token_ids, snapshots)
        scheduler = getattr(self.engine, "scheduler", None)
        saved_batch = (
            getattr(scheduler, "max_num_batched_tokens", None)
            if capture is not None
            else None
        )
        if saved_batch is not None:
            # Force one block per prefill step so the engine reports every
            # block boundary to the snapshot callback.
            scheduler.max_num_batched_tokens = min(
                int(saved_batch), self.layout.block_size
            )
        try:
            if payload is not None:
                LOGGER.info(
                    "KV pool prefill: prefix_tokens=%d remaining=%d",
                    payload["num_tokens"],
                    len(token_ids) - payload["num_tokens"],
                )
                try:
                    result = self.engine.prefill_with_prefix(
                        token_ids,
                        sampling_params,
                        prefix={
                            "num_blocks": payload["num_blocks"],
                            "num_tokens": payload["num_tokens"],
                            "state_key": payload["state_key"],
                        },
                        prefix_block_ids=payload["prefix_block_ids"],
                        prefix_state_slot=payload["state_slot"],
                        kv_loaded=True,
                        hold_blocks=True,
                        on_block_complete=capture,
                        state_snapshot=capture is not None,
                    )
                except BaseException:
                    self.block_manager.deallocate_blocks(payload["prefix_block_ids"])
                    if payload["state_slot"] >= 0:
                        self.block_manager.deallocate_state_slot(payload["state_slot"])
                    self._release_snapshot_slots(snapshots)
                    raise
            elif capture is not None:
                result = self.engine.prefill_with_prefix(
                    token_ids,
                    sampling_params,
                    prefix=None,
                    hold_blocks=True,
                    on_block_complete=capture,
                    state_snapshot=True,
                )
            else:
                result = self.engine.prefill(
                    token_ids, sampling_params, hold_blocks=True
                )
        finally:
            if saved_batch is not None and scheduler is not None:
                scheduler.max_num_batched_tokens = saved_batch
        result.setdefault("request_id", request_id)

        seq_id = result.get("seq_id")
        if seq_id is None or not result.get("held", False):
            result.setdefault("held", False)
            return result

        self._retain_hold(seq_id, "prefill")
        try:
            if self.role == PRODUCER:
                self._retain_hold(seq_id, "transfer")
                try:
                    handoff = self._build_handoff(result, request_id)
                except BaseException:
                    self._release_hold(seq_id, "transfer")
                    raise
                result["kv_transfer_params"] = handoff.to_params()
                result["transfer_id"] = handoff.transfer_id
                LOGGER.info(
                    "TE handoff: transfer=%s blocks=%d state=%d",
                    handoff.transfer_id,
                    len(handoff.remote_block_ids),
                    handoff.remote_state_id,
                )
            if self.pool_enabled:
                new_tokens = len(token_ids) - (
                    payload["num_tokens"] if payload is not None else 0
                )
                if (
                    payload is not None
                    and not snapshots
                    and new_tokens < self.layout.block_size
                ):
                    LOGGER.info(
                        "KV pool put skipped: prefix already covers every "
                        "complete block"
                    )
                else:
                    self._retain_hold(seq_id, "pool")
                    if snapshots:
                        accepted = self._submit_snapshot_puts(seq_id, snapshots)
                    else:
                        accepted = self._submit_pool_puts(seq_id)
                    if not accepted:
                        self._release_hold(seq_id, "pool")
                    else:
                        LOGGER.info(
                            "KV pool put submitted: seq=%s tasks=%d snapshots=%d",
                            seq_id,
                            len(accepted),
                            len(snapshots),
                        )
        finally:
            self._release_hold(seq_id, "prefill")
        return result

    def prefill_with_prefix(
        self, prompt, sampling_params, prefix=None, **kwargs
    ):
        """Adapter used by ``/internal/generate`` for the prefill role."""
        return self.prefill(
            prompt,
            sampling_params,
            prefix_match=prefix,
            request_id=kwargs.get("request_id"),
        )

    def _sequence_for(self, seq_id: int) -> Any | None:
        getter = getattr(self.engine, "held_sequence", None)
        if callable(getter):
            seq = getter(seq_id)
            if seq is not None:
                return seq
        for name in ("waiting", "running"):
            container = getattr(getattr(self.engine, "scheduler", None), name, ())
            for seq in container:
                if int(getattr(seq, "seq_id", -1)) == int(seq_id):
                    return seq
        return None

    def _submit_pool_puts(self, seq_id: int) -> list[Any]:
        seq = self._sequence_for(seq_id)
        if seq is None:
            return []
        try:
            return list(self.coordinator.submit_puts([seq], self, None))
        except Exception:
            LOGGER.warning("KV pool put submission failed", exc_info=True)
            return []

    def _snapshot_callback(
        self, prompt: Sequence[int], snapshots: list[tuple[str, int, int]]
    ):
        """Return an ``on_block_complete`` hook for ``state_snapshots=block``.

        The engine exports the recurrent state at each complete block
        boundary. Copy it into a spare state slot so the pool put can reference
        device memory; the slot is released when the put completes.
        """
        if (
            not self.pool_enabled
            or self._state_snapshots != "block"
            or not self.layout.state_specs
            or self.layout.num_state_slots <= 0
        ):
            return None
        block_size = self.layout.block_size
        prompt = list(prompt)

        def capture(seq: Any) -> None:
            boundary = int(getattr(seq, "num_cached_tokens", 0))
            if boundary <= 0 or boundary % block_size or boundary >= len(prompt):
                return
            hashes = self.prefix.block_hashes(prompt)[: boundary // block_size]
            if not hashes:
                return
            prefix_hash = hashes[-1]
            if any(item[0] == prefix_hash for item in snapshots):
                return
            block_index = boundary // block_size - 1
            block_ids = list(getattr(seq, "block_table", ()))
            if block_index < 0 or block_index >= len(block_ids):
                return
            state = getattr(seq, "state_snapshot", None)
            slot = -1
            if state is not None:
                try:
                    slot = int(self.block_manager.allocate_state_slot())
                except (ValueError, TypeError):
                    LOGGER.warning(
                        "no free state slot for a block snapshot at %d", boundary
                    )
                    slot = -1
                else:
                    try:
                        self.engine.model_runner.call("import_state", slot, state)
                    except Exception:
                        LOGGER.warning(
                            "state snapshot import failed at %d", boundary,
                            exc_info=True,
                        )
                        self.block_manager.deallocate_state_slot(slot)
                        slot = -1
            snapshots.append((prefix_hash, int(block_ids[block_index]), slot))
            LOGGER.info(
                "KV pool block snapshot: tokens=%d block=%d state=%d",
                boundary,
                int(block_ids[block_index]),
                slot,
            )

        return capture

    def _release_snapshot_slots(
        self, snapshots: Sequence[tuple[str, int, int]]
    ) -> None:
        for _, _, slot in snapshots:
            if slot >= 0:
                try:
                    self.block_manager.deallocate_state_slot(slot)
                except (ValueError, TypeError):
                    LOGGER.debug("snapshot slot %d was already released", slot)

    def _submit_snapshot_puts(
        self, seq_id: int, snapshots: Sequence[tuple[str, int, int]]
    ) -> list[Any]:
        seq = self._sequence_for(seq_id)
        if seq is None:
            self._release_snapshot_slots(snapshots)
            return []
        items: list[PutItem] = []
        for prefix_hash, block_id, slot in snapshots:
            items.append(
                PutItem(self.prefix.kv_key(prefix_hash), self._block_segments(block_id))
            )
            if slot >= 0:
                items.append(
                    PutItem(
                        self.prefix.state_key(prefix_hash),
                        self._state_segments(slot),
                    )
                )
        if not items:
            self._release_snapshot_slots(snapshots)
            return []
        request_id = str(getattr(seq, "request_id", None) or seq.seq_id)
        task = PoolPutTask(request_id, tuple(items), seq_id=int(seq_id))
        self._snapshot_slots[task.task_id] = [
            slot for _, _, slot in snapshots if slot >= 0
        ]
        try:
            submitted = self.coordinator.submit_task(seq, task, self, None)
        except Exception:
            LOGGER.warning("KV pool snapshot put submission failed", exc_info=True)
            submitted = False
        if not submitted:
            self._snapshot_slots.pop(task.task_id, None)
            self._release_snapshot_slots(snapshots)
            return []
        return [task]

    def _build_handoff(
        self, result: Mapping[str, Any], request_id: str
    ) -> PDHandoff:
        self.ensure_transfer_ready()
        seq_id = int(result["seq_id"])
        block_ids = tuple(int(block_id) for block_id in result.get("block_table") or ())
        self._te_seq_by_blocks[block_ids] = seq_id
        transfer_id = f"xfer-{uuid.uuid4().hex}"
        view = dict(result)
        if self.layout.num_state_slots <= 0:
            # The engine allocates a state slot even for layouts without one;
            # the handoff contract only carries state when the layout has it.
            view["state_slot"] = -1
        try:
            return self.prefill_transfer.handoff(
                view,
                transfer_id=transfer_id,
                remote_request_id=request_id,
                eos_token_id=self._eos_token_id(),
            )
        except BaseException:
            self._te_seq_by_blocks.pop(block_ids, None)
            raise

    def _eos_token_id(self) -> int:
        eos = getattr(getattr(self.engine, "config", None), "eos", -1)
        return int(eos) if isinstance(eos, (int, float)) else -1

    # ------------------------------------------------------------------
    # transfer engine notifications
    # ------------------------------------------------------------------
    def poll_notifies(self, now: float | None = None) -> list[str]:
        """Consume TE notifies and release expired prefill holds."""
        if self.prefill_transfer is None:
            return []
        before = set(self.prefill_transfer.pending_ids)
        try:
            messages = self._pending_notifies()
        except Exception:
            LOGGER.debug("TE get_notifies failed", exc_info=True)
            messages = []
        for message in messages:
            try:
                self.prefill_transfer.handle_notify(message)
            except Exception:
                LOGGER.warning("TE notify handling failed", exc_info=True)
        self.prefill_transfer.release_timeout(now)
        after = set(self.prefill_transfer.pending_ids)
        released = sorted(before - after)
        if released:
            LOGGER.info("TE notify released transfers: %s", released)
        return released

    def _pending_notifies(self) -> list[Any]:
        if self.te is None:
            return []
        getter = getattr(self.te, "get_notifies", None)
        if not callable(getter):
            return []
        return list(getter())

    # ------------------------------------------------------------------
    # decode pull
    # ------------------------------------------------------------------
    def parse_handoff(self, kv_transfer_params: Any) -> PDHandoff:
        if isinstance(kv_transfer_params, PDHandoff):
            return kv_transfer_params
        if isinstance(kv_transfer_params, Mapping):
            return PDHandoff.from_dict(kv_transfer_params)
        if isinstance(kv_transfer_params, (str, bytes, bytearray)):
            return PDHandoff.from_json(kv_transfer_params)
        raise TypeError("kv_transfer_params must be a PDHandoff, mapping or JSON")

    @_locked
    def pull(
        self,
        kv_transfer_params: Any,
        sampling_params: SamplingParams,
        request_id: str | None = None,
    ) -> tuple[int, list[int]]:
        """Pull a remote prefill and resume decoding locally."""
        handoff = self.parse_handoff(kv_transfer_params)
        self.ensure_transfer_ready()
        handoff.validate_fingerprint(self.layout.fingerprint)
        decoded = self.decode_transfer.transfer(handoff)
        try:
            seq_id, completion = self.engine.import_prefilled_blocks(
                handoff.token_ids,
                handoff.num_prompt_tokens,
                decoded.local_block_ids,
                decoded.local_state_id,
                sampling_params,
            )
        except BaseException:
            self.block_manager.deallocate_blocks(list(decoded.local_block_ids))
            self.block_manager.deallocate_state_slot(decoded.local_state_id)
            raise
        if request_id is not None:
            self._requests[str(request_id)] = int(seq_id)
        LOGGER.info(
            "TE pull complete: transfer=%s blocks=%d state=%d bytes=%d",
            decoded.transfer_id,
            len(decoded.local_block_ids),
            decoded.local_state_id,
            decoded.nbytes,
        )
        return seq_id, list(completion)

    # ------------------------------------------------------------------
    # generation
    # ------------------------------------------------------------------
    async def generate(
        self,
        prompt,
        sampling_params,
        request_id: str | None = None,
        stop: Sequence[str] | str | None = None,
        kv_transfer_params: Any = None,
    ):
        request_id = request_id or f"cmpl-{uuid.uuid4().hex}"
        token_ids = list(prompt)
        seq_id = None
        if kv_transfer_params:
            seq_id, initial = await asyncio.to_thread(
                self.pull, kv_transfer_params, sampling_params, request_id
            )
            num_prompt_tokens = len(token_ids)
            if num_prompt_tokens <= 0:
                num_prompt_tokens = len(initial)
        elif self.role == PRODUCER:
            result = await asyncio.to_thread(
                self.prefill, token_ids, sampling_params, request_id=request_id
            )
            all_tokens = list(result.get("token_ids") or [])
            num_prompt_tokens = int(
                result.get("num_prompt_tokens") or len(token_ids)
            )
            completion = all_tokens[num_prompt_tokens:]
            text = self._decode_text(completion)
            event = self._event(
                request_id,
                int(result.get("seq_id", -1)),
                completion,
                text,
                text,
                True,
                "length",
                num_prompt_tokens,
            )
            event["kv_transfer_params"] = result.get("kv_transfer_params")
            yield event
            return
        else:
            seq_id = await asyncio.to_thread(
                self.engine.add_request, token_ids, sampling_params
            )
            initial = []
            num_prompt_tokens = len(token_ids)
            self._requests[request_id] = int(seq_id)
        stop_list = self._normalize_stop(stop)
        finished = False
        try:
            async for event in self._stream(
                int(seq_id), list(initial), request_id, stop_list, num_prompt_tokens
            ):
                if event.get("finished"):
                    finished = True
                yield event
        finally:
            self._requests.pop(request_id, None)
            if seq_id is not None:
                self._last_updates.pop(int(seq_id), None)
            if not finished and seq_id is not None:
                self._safe_abort(int(seq_id))

    async def _stream(
        self,
        seq_id: int,
        initial: list[int],
        request_id: str,
        stop: list[str],
        num_prompt_tokens: int,
    ):
        tokens = list(initial)
        prev_text = self._decode_text(tokens)
        idle = 0
        while True:
            updates = await asyncio.to_thread(self._step_updates)
            found = None
            for update in updates:
                if int(update[0]) == seq_id:
                    found = (list(update[1]), bool(update[2]))
            if found is None:
                cached = self._last_updates.get(seq_id)
                if cached is not None:
                    cached_tokens, cached_finished = cached
                    if cached_finished or len(cached_tokens) > len(tokens):
                        found = (list(cached_tokens), cached_finished)
            if found is None:
                if not self._sequence_alive(seq_id):
                    text = self._decode_text(tokens)
                    yield self._event(
                        request_id, seq_id, tokens, text, "", True, "length",
                        num_prompt_tokens,
                    )
                    return
                idle += 1
                if idle > self._max_idle_steps:
                    raise RuntimeError(
                        f"sequence {seq_id} was never scheduled by the engine"
                    )
                await asyncio.sleep(0.001)
                continue
            idle = 0
            tokens, finished = found
            text = self._decode_text(tokens)
            stop_index = self._find_stop(text, stop)
            if stop_index is not None:
                text = text[:stop_index]
                delta = self._delta_text(text, prev_text)
                yield self._event(
                    request_id, seq_id, tokens, text, delta, True, "stop",
                    num_prompt_tokens,
                )
                self._safe_abort(seq_id)
                return
            delta = self._delta_text(text, prev_text)
            prev_text = text
            if finished:
                reason = "stop" if tokens and tokens[-1] == self._eos_token_id() else "length"
                yield self._event(
                    request_id, seq_id, tokens, text, delta, True, reason,
                    num_prompt_tokens,
                )
                return
            yield self._event(
                request_id, seq_id, tokens, text, delta, False, None,
                num_prompt_tokens,
            )

    _max_idle_steps = 60_000

    @_locked
    def _step_updates(self) -> list[Any]:
        self.maintain()
        has_work = getattr(self.engine, "has_work", None)
        if callable(has_work) and not has_work():
            return []
        updates, _ = self.engine.step_updates()
        for update in updates:
            seq_id, token_ids, finished = update
            self._last_updates[int(seq_id)] = (list(token_ids), bool(finished))
        return list(updates)

    def _sequence_alive(self, seq_id: int) -> bool:
        scheduler = getattr(self.engine, "scheduler", None)
        contains = getattr(scheduler, "contains", None)
        if callable(contains):
            return bool(contains(seq_id))
        for name in ("waiting", "running"):
            for seq in getattr(scheduler, name, ()):
                if int(getattr(seq, "seq_id", -1)) == seq_id:
                    return True
        return False

    def _event(
        self,
        request_id: str,
        seq_id: int,
        token_ids: list[int],
        text: str,
        delta_text: str,
        finished: bool,
        finish_reason: str | None,
        num_prompt_tokens: int,
    ) -> dict[str, Any]:
        completion = list(token_ids)
        return {
            "request_id": request_id,
            "seq_id": seq_id,
            "token_ids": completion,
            "text": text,
            "delta_text": delta_text,
            "finished": finished,
            "finish_reason": finish_reason,
            "num_prompt_tokens": num_prompt_tokens,
            "num_generated_tokens": len(completion),
        }

    def _decode_text(self, token_ids: list[int]) -> str:
        tokenizer = getattr(self.engine, "tokenizer", None)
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

    @staticmethod
    def _delta_text(text: str, prev_text: str) -> str:
        if text.startswith(prev_text):
            return text[len(prev_text):]
        if prev_text.startswith(text):
            return ""
        return text

    @staticmethod
    def _normalize_stop(stop: Sequence[str] | str | None) -> list[str]:
        if stop is None:
            return []
        if isinstance(stop, str):
            return [stop] if stop else []
        return [item for item in stop if item]

    @staticmethod
    def _find_stop(text: str, stops: Sequence[str]) -> int | None:
        best = None
        for item in stops:
            if not item:
                continue
            index = text.find(item)
            if index != -1 and (best is None or index < best):
                best = index
        return best

    def _safe_abort(self, seq_id: int) -> None:
        try:
            self.engine.abort_request(seq_id)
        except Exception:
            LOGGER.warning("abort of sequence %s failed", seq_id, exc_info=True)

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------
    @property
    def config(self) -> Any:
        return getattr(self.engine, "config", None)

    @property
    def tokenizer(self) -> Any:
        return getattr(self.engine, "tokenizer", None)

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    @_locked
    def abort_request(self, request_id: Any) -> bool:
        """Abort by router request id (falls back to a raw sequence id)."""
        seq_id = self._requests.get(str(request_id))
        if seq_id is None:
            try:
                seq_id = int(request_id)
            except (TypeError, ValueError):
                return False
        self._requests.pop(str(request_id), None)
        return bool(self.engine.abort_request(seq_id))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Drain the put worker first so pinned memory is not released while a
        # pool put is still reading from it.
        if self.pool_worker is not None:
            try:
                self.pool_worker.close()
            except Exception:
                LOGGER.warning("KV pool worker close failed", exc_info=True)
        if self.coordinator is not None:
            try:
                self.coordinator.close()
            except Exception:
                LOGGER.warning("KV pool coordinator close failed", exc_info=True)
        if self._owns_pool_client and self.pool_client is not None:
            try:
                self.pool_client.close()
            except Exception:
                LOGGER.warning("KV pool client close failed", exc_info=True)


__all__ = ["MooncakeConfig", "WorkerRuntime"]
