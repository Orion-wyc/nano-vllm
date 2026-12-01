"""P/D transfer workers built on top of the Mooncake transfer engine.

``PrefillTransfer`` pins the blocks produced by prefill and publishes a
:class:`~nanovllm.serving.pd_handoff.PDHandoff`.  ``DecodeTransfer`` validates
the handoff fingerprint, allocates local blocks, turns the handoff into
:class:`~nanovllm.serving.transfer_engine.PullRange` objects and issues one
batched TE Read.  Both classes accept an injected TE and callbacks so the whole
flow can be tested without Mooncake.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .layout import KVLayout
from .pd_handoff import (
    NOTIFY_TYPE,
    PDHandoff,
    build_pull_notify,
    parse_pull_notify,
)
from .transfer_engine import PullRange


def _as_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _int_sequence(values: Any, name: str) -> list[int]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of integers")
    return [_as_int(value, f"{name}[]", minimum=0) for value in values]


def _normalize_bases(values: Any, count: int, name: str) -> list[int]:
    if values is None:
        return [0] * count
    bases = _int_sequence(values, name)
    if len(bases) != count:
        raise ValueError(f"{name} must contain {count} pointers, got {len(bases)}")
    return bases


def _check_block_id(value: Any, num_blocks: int, name: str) -> int:
    value = _as_int(value, name, minimum=0)
    if value >= num_blocks:
        raise ValueError(
            f"{name} must be in [0, {num_blocks}), got {value}"
        )
    return value


def build_pull_ranges(
    handoff: PDHandoff,
    layout: KVLayout,
    local_block_ids: Sequence[int],
    local_state_id: int,
    *,
    local_planes_base: Sequence[int] | None = None,
    local_state_bases: Sequence[int] | None = None,
    local_block_stride: int | None = None,
) -> list[PullRange]:
    """Map remote KV/state regions onto local buffers.

    One range is emitted per ``(kv, layer)`` plane per block.  Adjacent blocks
    are merged only when both remote and local block ids are contiguous and
    both sides use a tight ``plane_bytes`` stride, so a merged range never
    crosses block padding.  When local base pointers are omitted the returned
    ``dst`` values are byte offsets into the local cache.
    """
    if not isinstance(handoff, PDHandoff):
        raise TypeError("handoff must be a PDHandoff")
    if not isinstance(layout, KVLayout):
        raise TypeError("layout must be a KVLayout")

    metadata = handoff.agent_metadata
    remote_ids = _int_sequence(handoff.remote_block_ids, "remote_block_ids")
    local_ids = [
        _check_block_id(value, layout.num_blocks, "local_block_ids")
        for value in local_block_ids
    ]
    if len(remote_ids) != len(local_ids):
        raise ValueError(
            "remote/local block count mismatch: "
            f"{len(remote_ids)} != {len(local_ids)}"
        )
    if metadata.block_bytes != layout.plane_bytes:
        raise ValueError(
            "remote block_bytes does not match the local layout: "
            f"{metadata.block_bytes} != {layout.plane_bytes}"
        )

    plane_bytes = layout.plane_bytes
    local_stride = (
        plane_bytes
        if local_block_stride is None
        else _as_int(local_block_stride, "local_block_stride", minimum=plane_bytes)
    )
    remote_bases = _normalize_bases(
        metadata.planes_base, layout.num_planes, "planes_base"
    )
    local_bases = _normalize_bases(
        local_planes_base, layout.num_planes, "local_planes_base"
    )
    merge = metadata.block_stride == plane_bytes and local_stride == plane_bytes

    ranges: list[PullRange] = []
    for plane in range(layout.num_planes):
        run_remote = 0
        run_local = 0
        run_count = 0
        for remote_id, local_id in zip(remote_ids, local_ids):
            if (
                run_count
                and remote_id == run_remote + run_count
                and local_id == run_local + run_count
                and merge
            ):
                run_count += 1
                continue
            if run_count:
                ranges.append(
                    PullRange(
                        src=remote_bases[plane] + run_remote * metadata.block_stride,
                        dst=local_bases[plane] + run_local * local_stride,
                        length=run_count * plane_bytes,
                        kind="block",
                    )
                )
            run_remote = remote_id
            run_local = local_id
            run_count = 1
        if run_count:
            ranges.append(
                PullRange(
                    src=remote_bases[plane] + run_remote * metadata.block_stride,
                    dst=local_bases[plane] + run_local * local_stride,
                    length=run_count * plane_bytes,
                    kind="block",
                )
            )

    if handoff.state_bytes > 0:
        if local_state_id is None or local_state_id < 0:
            raise ValueError("local_state_id is required for a state handoff")
        local_state_id = _as_int(local_state_id, "local_state_id", minimum=0)
        if local_state_id >= layout.num_state_slots:
            raise ValueError(
                "local_state_id must be in "
                f"[0, {layout.num_state_slots}), got {local_state_id}"
            )
        if handoff.remote_state_id < 0:
            raise ValueError("remote_state_id is required for a state handoff")
        specs = layout.state_specs
        if not specs:
            raise ValueError("layout has no state tensors but handoff has state")
        remote_state_bases = _normalize_bases(
            metadata.state_bases, len(specs), "state_bases"
        )
        local_state_ptrs = _normalize_bases(
            local_state_bases, len(specs), "local_state_bases"
        )
        total = sum(spec.stride_bytes for spec in specs)
        if total != handoff.state_bytes:
            raise ValueError(
                "state slot size mismatch: "
                f"remote={handoff.state_bytes}, local={total}"
            )
        for spec, remote_base, local_base in zip(
            specs, remote_state_bases, local_state_ptrs
        ):
            ranges.append(
                PullRange(
                    src=remote_base + handoff.remote_state_id * spec.stride_bytes,
                    dst=local_base + local_state_id * spec.stride_bytes,
                    length=spec.stride_bytes,
                    kind="state",
                )
            )
    return ranges


@dataclass(frozen=True)
class DecodeResult:
    """Outcome of a decode-side pull."""

    transfer_id: str
    local_block_ids: tuple[int, ...]
    local_state_id: int
    ranges: tuple[PullRange, ...]
    nbytes: int


@dataclass(frozen=True)
class _PendingTransfer:
    transfer_id: str
    remote_request_id: str
    block_ids: tuple[int, ...]
    generation: int
    deadline: float


class PrefillTransfer:
    """Pin prefill blocks until Decode reports ``pd_pull_done``."""

    def __init__(
        self,
        te: Any,
        layout: KVLayout,
        registry: Any,
        *,
        pin_blocks: Callable[[Sequence[int]], None] | None = None,
        unpin_blocks: Callable[[Sequence[int]], None] | None = None,
        notify_timeout_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        if not isinstance(layout, KVLayout):
            raise TypeError("layout must be a KVLayout")
        if notify_timeout_s <= 0:
            raise ValueError("notify_timeout_s must be positive")
        self.te = te
        self.layout = layout
        self.registry = registry
        self._pin = pin_blocks or _noop
        self._unpin = unpin_blocks or _noop
        self._timeout = float(notify_timeout_s)
        self._clock = clock
        self._pending: dict[str, _PendingTransfer] = {}
        self._lock = threading.Lock()

    @property
    def pending_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._pending)

    @property
    def num_pending(self) -> int:
        with self._lock:
            return len(self._pending)

    def handoff(
        self,
        result: Mapping[str, Any] | None = None,
        *,
        transfer_id: str,
        remote_request_id: str,
        token_ids: Sequence[int] | None = None,
        num_prompt_tokens: int | None = None,
        first_token: int | None = None,
        eos_token_id: int,
        block_ids: Sequence[int] | None = None,
        state_slot: int = -1,
    ) -> PDHandoff:
        """Pin blocks and build the handoff returned to the router.

        Passing ``result`` builds the handoff from an engine prefill result
        mapping; otherwise ``token_ids``, ``num_prompt_tokens``,
        ``first_token`` and ``block_ids`` are required.
        """
        if result is not None:
            if any(
                value is not None
                for value in (
                    token_ids,
                    num_prompt_tokens,
                    first_token,
                    block_ids,
                )
            ):
                raise ValueError(
                    "pass either result or explicit prefill fields, not both"
                )
            return self.handoff_from_result(
                result,
                transfer_id=transfer_id,
                remote_request_id=remote_request_id,
                eos_token_id=eos_token_id,
            )
        if (
            token_ids is None
            or num_prompt_tokens is None
            or first_token is None
            or block_ids is None
        ):
            raise TypeError(
                "handoff requires token_ids, num_prompt_tokens, first_token "
                "and block_ids when result is not given"
            )
        if not isinstance(transfer_id, str) or not transfer_id:
            raise ValueError("transfer_id must be a non-empty string")
        if not isinstance(remote_request_id, str) or not remote_request_id:
            raise ValueError("remote_request_id must be a non-empty string")
        blocks = tuple(
            _check_block_id(value, self.layout.num_blocks, "block_ids")
            for value in block_ids
        )
        if not blocks:
            raise ValueError("block_ids must not be empty")

        if self.layout.num_state_slots == 0:
            if state_slot not in (-1, None):
                raise ValueError("layout has no state slots")
            state_slot = -1
        else:
            state_slot = _as_int(state_slot, "state_slot", minimum=0)
            if state_slot >= self.layout.num_state_slots:
                raise ValueError(
                    "state_slot must be in "
                    f"[0, {self.layout.num_state_slots}), got {state_slot}"
                )

        metadata = self.registry.agent_metadata()
        handoff = PDHandoff(
            transfer_id=transfer_id,
            remote_request_id=remote_request_id,
            token_ids=list(token_ids),
            num_prompt_tokens=num_prompt_tokens,
            first_token=first_token,
            eos_token_id=eos_token_id,
            block_size=self.layout.block_size,
            remote_block_ids=list(blocks),
            remote_state_id=state_slot,
            state_bytes=metadata.state_bytes,
            target_segment=metadata.segment,
            target_generation=metadata.generation,
            layout_version=self.layout.fingerprint,
            agent_metadata=metadata,
        )

        deadline = self._clock() + self._timeout
        with self._lock:
            if transfer_id in self._pending:
                raise ValueError(
                    f"transfer {transfer_id!r} is already pending"
                )
        self._pin(blocks)
        try:
            with self._lock:
                if transfer_id in self._pending:
                    raise ValueError(
                        f"transfer {transfer_id!r} is already pending"
                    )
                self._pending[transfer_id] = _PendingTransfer(
                    transfer_id=transfer_id,
                    remote_request_id=remote_request_id,
                    block_ids=blocks,
                    generation=metadata.generation,
                    deadline=deadline,
                )
        except Exception:
            self._unpin(blocks)
            raise
        return handoff

    def handoff_from_result(
        self,
        result: Mapping[str, Any],
        *,
        transfer_id: str,
        remote_request_id: str,
        eos_token_id: int,
    ) -> PDHandoff:
        """Build a handoff directly from an engine prefill result mapping."""
        if not isinstance(result, Mapping):
            raise TypeError("result must be a mapping")
        token_ids = result.get("token_ids")
        num_prompt_tokens = result.get("num_prompt_tokens")
        if token_ids is None or num_prompt_tokens is None:
            raise ValueError("result must contain token_ids and num_prompt_tokens")
        block_ids = result.get("block_ids")
        if block_ids is None:
            block_ids = result.get("block_table")
        if block_ids is None:
            raise ValueError("result must contain block_ids or block_table")
        first_token = result.get("first_token")
        if first_token is None:
            index = int(num_prompt_tokens)
            token_ids = list(token_ids)
            first_token = int(token_ids[index]) if len(token_ids) > index else -1
        state_slot = int(result.get("state_slot", -1))
        return self.handoff(
            transfer_id=transfer_id,
            remote_request_id=remote_request_id,
            token_ids=token_ids,
            num_prompt_tokens=int(num_prompt_tokens),
            first_token=int(first_token),
            eos_token_id=eos_token_id,
            block_ids=block_ids,
            state_slot=state_slot,
        )

    def handle_notify(self, message: Any) -> bool:
        """Release a pending transfer exactly once; stale notifies are ignored."""
        payload = parse_pull_notify(message)
        if payload is None or payload.get("type") != NOTIFY_TYPE:
            return False
        status = str(payload.get("status", "ok"))
        if status not in ("ok", "success"):
            return False
        request_id = str(payload.get("request_id") or "")
        transfer_id = str(payload.get("transfer_id") or "")
        generation = payload.get("generation")
        try:
            generation = None if generation is None else int(generation)
        except (TypeError, ValueError):
            generation = None

        pending: _PendingTransfer | None = None
        with self._lock:
            if request_id:
                pending = next(
                    (
                        item
                        for item in self._pending.values()
                        if item.remote_request_id == request_id
                    ),
                    None,
                )
            if pending is None and transfer_id:
                pending = self._pending.get(transfer_id)
            if pending is None:
                return False
            if generation is not None and generation != pending.generation:
                return False
            self._pending.pop(pending.transfer_id, None)
        self._unpin(pending.block_ids)
        return True

    def release_timeout(self, now: float | None = None) -> list[str]:
        """Release every pin whose notify deadline has passed."""
        current = self._clock() if now is None else float(now)
        with self._lock:
            expired = [
                item
                for item in self._pending.values()
                if item.deadline <= current
            ]
            for item in expired:
                self._pending.pop(item.transfer_id, None)
        for item in expired:
            self._unpin(item.block_ids)
        return [item.transfer_id for item in expired]


def _noop(_: Sequence[int]) -> None:
    return None


class DecodeTransfer:
    """Allocate local slots, pull remote KV/state and notify prefill."""

    def __init__(
        self,
        te: Any,
        layout: KVLayout,
        *,
        allocate_blocks: Callable[[int], Sequence[int]] | None = None,
        allocate_state: Callable[[], int] | None = None,
        release_blocks: Callable[[Sequence[int]], None] | None = None,
        release_state: Callable[[int], None] | None = None,
        local_planes_base: Sequence[int] | None = None,
        local_state_bases: Sequence[int] | None = None,
        local_block_stride: int | None = None,
    ):
        if not isinstance(layout, KVLayout):
            raise TypeError("layout must be a KVLayout")
        self.te = te
        self.layout = layout
        self._allocate_blocks = allocate_blocks
        self._allocate_state = allocate_state
        self._release_blocks = release_blocks or (lambda _: None)
        self._release_state = release_state or (lambda _: None)
        self._local_planes_base = (
            None if local_planes_base is None else list(local_planes_base)
        )
        self._local_state_bases = (
            None if local_state_bases is None else list(local_state_bases)
        )
        self._local_block_stride = local_block_stride

    def transfer(
        self,
        handoff: PDHandoff,
        *,
        local_block_ids: Sequence[int] | None = None,
        local_state_id: int | None = None,
        notify_name: str | None = None,
    ) -> DecodeResult:
        """Execute one pull and return the local block ids and state slot."""
        if not isinstance(handoff, PDHandoff):
            raise TypeError("handoff must be a PDHandoff")
        handoff.validate_fingerprint(self.layout.fingerprint)

        remote_count = len(handoff.remote_block_ids)
        allocated_blocks = False
        allocated_state = False
        local_ids: tuple[int, ...] = ()
        state_slot = -1
        try:
            if local_block_ids is None:
                if self._allocate_blocks is None:
                    raise ValueError(
                        "local_block_ids is required when no allocate_blocks "
                        "callback is configured"
                    )
                local_block_ids = self._allocate_blocks(remote_count)
                allocated_blocks = True
            local_ids = tuple(
                _check_block_id(value, self.layout.num_blocks, "local_block_ids")
                for value in local_block_ids
            )
            if len(local_ids) != remote_count:
                raise ValueError(
                    "local block count mismatch: "
                    f"{len(local_ids)} != {remote_count}"
                )

            if handoff.state_bytes > 0:
                if local_state_id is None or int(local_state_id) < 0:
                    if self._allocate_state is None:
                        raise ValueError(
                            "local_state_id is required when no "
                            "allocate_state callback is configured"
                        )
                    state_slot = int(self._allocate_state())
                    allocated_state = True
                else:
                    state_slot = int(local_state_id)
                if not 0 <= state_slot < self.layout.num_state_slots:
                    raise ValueError(
                        "local_state_id must be in "
                        f"[0, {self.layout.num_state_slots}), got {state_slot}"
                    )

            ranges = build_pull_ranges(
                handoff,
                self.layout,
                local_ids,
                state_slot,
                local_planes_base=self._local_planes_base,
                local_state_bases=self._local_state_bases,
                local_block_stride=self._local_block_stride,
            )
            if not ranges:
                raise ValueError("handoff produced no transfer ranges")
            nbytes = sum(item.length for item in ranges)
            payload = build_pull_notify(handoff, nbytes=nbytes)
            name = notify_name or handoff.transfer_id
            self.te.read_with_notify(
                handoff.target_segment,
                ranges,
                (name, payload),
            )
        except Exception:
            if allocated_blocks:
                self._release_blocks(local_ids)
            if allocated_state:
                self._release_state(state_slot)
            raise

        return DecodeResult(
            transfer_id=handoff.transfer_id,
            local_block_ids=local_ids,
            local_state_id=state_slot,
            ranges=tuple(ranges),
            nbytes=nbytes,
        )
