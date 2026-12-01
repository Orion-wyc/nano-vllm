"""Register a worker's live KV cache and recurrent state with the TE.

:class:`LiveKVRegistry` is the authoritative bridge between
:class:`~nanovllm.serving.layout.KVLayout` and the transfer engine.  It checks
that the tensors really match the layout, registers one region per
``(kv, layer)`` plane plus one region per state tensor, and exposes the
metadata Decode needs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .layout import KVLayout, StateSpec
from .pd_handoff import AgentMetadata

# Ascend HIXL only exports memory at the start of an aligned allocation; small
# tensors allocated inside a block must be registered through the enclosing
# 2 MiB block. The same granularity is used by Mooncake's store registration.
REGISTRATION_ALIGNMENT = 2 << 20


def merge_registration_segments(
    segments: Sequence[tuple[int, int]],
    alignment: int = REGISTRATION_ALIGNMENT,
) -> tuple[tuple[int, int], ...]:
    """Align ``(ptr, nbytes)`` regions and merge every overlap or adjacency."""
    if alignment <= 0 or alignment & (alignment - 1):
        raise ValueError("alignment must be a positive power of two")
    spans: list[tuple[int, int]] = []
    for ptr, nbytes in segments:
        if ptr < 0:
            raise ValueError(f"segment pointer must be non-negative, got {ptr}")
        if nbytes <= 0:
            raise ValueError(f"segment size must be positive, got {nbytes}")
        start = ptr // alignment * alignment
        end = (ptr + nbytes + alignment - 1) // alignment * alignment
        spans.append((start, end))
    if not spans:
        return ()
    spans.sort()
    merged: list[list[int]] = [list(spans[0])]
    for start, end in spans[1:]:
        current = merged[-1]
        if start <= current[1]:
            current[1] = max(current[1], end)
        else:
            merged.append([start, end])
    return tuple((start, end - start) for start, end in merged)



def _normalize_state_tensors(
    layout: KVLayout,
    state_tensors: Mapping[str, torch.Tensor]
    | Sequence[tuple[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    if isinstance(state_tensors, Mapping):
        items = list(state_tensors.items())
    elif isinstance(state_tensors, Sequence) and not isinstance(
        state_tensors, (str, bytes)
    ):
        items = []
        for entry in state_tensors:
            if (
                not isinstance(entry, Sequence)
                or isinstance(entry, (str, bytes))
                or len(entry) != 2
            ):
                raise ValueError(
                    "state_tensors entries must be (name, tensor) pairs"
                )
            items.append((entry[0], entry[1]))
    else:
        raise TypeError(
            "state_tensors must be a mapping or a sequence of (name, tensor)"
        )

    by_name: dict[str, torch.Tensor] = {}
    for name, tensor in items:
        if not isinstance(name, str) or not name:
            raise ValueError("state tensor names must be non-empty strings")
        if name in by_name:
            raise ValueError(f"duplicate state tensor name {name!r}")
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"state tensor {name!r} must be a torch.Tensor")
        by_name[name] = tensor

    expected = {spec.name for spec in layout.state_specs}
    if set(by_name) != expected:
        missing = sorted(expected - set(by_name))
        extra = sorted(set(by_name) - expected)
        raise ValueError(
            "state tensors do not match the layout: "
            f"missing={missing}, unexpected={extra}"
        )
    return {spec.name: by_name[spec.name] for spec in layout.state_specs}


def _validate_kv_cache(layout: KVLayout, kv_cache: Any) -> None:
    if not isinstance(kv_cache, torch.Tensor):
        raise TypeError("kv_cache must be a torch.Tensor")
    if kv_cache.dim() != 6:
        raise ValueError(
            "kv_cache must have shape [2, layers, blocks, block_size, "
            f"heads, dim], got {tuple(kv_cache.shape)}"
        )
    expected_shape = (
        2,
        layout.num_kv_layers,
        layout.num_blocks,
        layout.block_size,
        layout.num_kv_heads,
        layout.head_dim,
    )
    actual_shape = tuple(int(size) for size in kv_cache.shape)
    if actual_shape != expected_shape:
        raise ValueError(
            f"kv_cache shape {actual_shape} does not match layout "
            f"{expected_shape}"
        )
    if kv_cache.element_size() != layout.dtype_itemsize:
        raise ValueError(
            f"kv_cache itemsize {kv_cache.element_size()} does not match "
            f"layout {layout.dtype_itemsize}"
        )
    if kv_cache.stride(5) != 1:
        raise ValueError("kv_cache dim -1 must be contiguous")
    if kv_cache.stride(4) != layout.head_dim:
        raise ValueError("kv_cache heads must be tightly packed")
    if kv_cache.stride(3) != layout.num_kv_heads * layout.head_dim:
        raise ValueError("kv_cache head dims must be tightly packed")
    itemsize = layout.dtype_itemsize
    if kv_cache.stride(2) * itemsize != layout.plane_bytes:
        raise ValueError(
            "kv_cache block stride does not match layout.plane_bytes"
        )
    if kv_cache.stride(1) * itemsize != layout.layer_stride:
        raise ValueError(
            "kv_cache layer stride does not match layout.layer_stride"
        )
    if kv_cache.stride(0) * itemsize != layout.kv_stride:
        raise ValueError("kv_cache kv stride does not match layout.kv_stride")

    base = int(kv_cache.data_ptr())
    for kv in range(2):
        for layer in range(layout.num_kv_layers):
            offset = kv * layout.kv_stride + layer * layout.layer_stride
            actual = int(kv_cache[kv, layer, 0].data_ptr()) - base
            if actual != offset:
                raise ValueError(
                    f"kv_cache plane ({kv}, {layer}) starts at {actual}, "
                    f"expected {offset}"
                )


def _validate_state_tensor(
    layout: KVLayout, spec: StateSpec, tensor: torch.Tensor
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"state tensor {spec.name!r} must be a torch.Tensor")
    if tensor.dim() != len(spec.shape) + 1:
        raise ValueError(
            f"state tensor {spec.name!r} must have one slot dimension plus "
            f"{len(spec.shape)} value dimensions, got {tuple(tensor.shape)}"
        )
    actual_shape = tuple(int(size) for size in tensor.shape[1:])
    if actual_shape != spec.shape:
        raise ValueError(
            f"state tensor {spec.name!r} value shape {actual_shape} does not "
            f"match layout {spec.shape}"
        )
    if int(tensor.shape[0]) != layout.num_state_slots:
        raise ValueError(
            f"state tensor {spec.name!r} has {int(tensor.shape[0])} slots, "
            f"expected {layout.num_state_slots}"
        )
    if tensor.element_size() != spec.dtype_itemsize:
        raise ValueError(
            f"state tensor {spec.name!r} itemsize {tensor.element_size()} "
            f"does not match layout {spec.dtype_itemsize}"
        )
    slot_bytes = int(tensor.stride(0)) * tensor.element_size()
    if slot_bytes != spec.stride_bytes:
        raise ValueError(
            f"state tensor {spec.name!r} slot stride {slot_bytes} does not "
            f"match layout {spec.stride_bytes}"
        )
    if not tensor[0].is_contiguous():
        raise ValueError(
            f"state tensor {spec.name!r} must be tightly packed per slot"
        )


class LiveKVRegistry:
    """Own the TE registration and metadata for one worker rank."""

    def __init__(
        self,
        layout: KVLayout,
        te: Any,
        kv_cache: torch.Tensor,
        state_tensors: Mapping[str, torch.Tensor]
        | Sequence[tuple[str, torch.Tensor]],
        engine_id: str,
        rank: int = 0,
        *,
        generation: int | None = None,
    ):
        if not isinstance(layout, KVLayout):
            raise TypeError("layout must be a KVLayout")
        if not isinstance(engine_id, str) or not engine_id:
            raise ValueError("engine_id must be a non-empty string")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
            raise ValueError("rank must be a non-negative integer")

        self.layout = layout
        self.te = te
        self.engine_id = engine_id
        self.rank = rank
        self.kv_cache = kv_cache
        self.state_tensors = _normalize_state_tensors(layout, state_tensors)

        _validate_kv_cache(layout, kv_cache)
        for spec in layout.state_specs:
            _validate_state_tensor(layout, spec, self.state_tensors[spec.name])

        kv_base = int(kv_cache.data_ptr())
        self.plane_bases: tuple[int, ...] = tuple(
            kv_base + kv * layout.kv_stride + layer * layout.layer_stride
            for kv in range(2)
            for layer in range(layout.num_kv_layers)
        )
        self.block_stride = layout.plane_bytes
        self.block_bytes = layout.plane_bytes
        self.state_bases: tuple[int, ...] = tuple(
            int(self.state_tensors[spec.name].data_ptr())
            for spec in layout.state_specs
        )
        self.state_slot_bytes: tuple[int, ...] = tuple(
            spec.stride_bytes for spec in layout.state_specs
        )
        self.state_bytes = sum(self.state_slot_bytes)
        self.generation = int(
            getattr(te, "generation", 0) if generation is None else generation
        )
        if self.generation < 0:
            raise ValueError("generation must be non-negative")
        self.segment = self._segment(te)
        self._registered = False
        self.register()

    @staticmethod
    def _segment(te: Any) -> str:
        segment = str(getattr(te, "segment", "") or "")
        if segment:
            return segment
        host = str(getattr(te, "host", "") or "")
        port = int(getattr(te, "rpc_port", -1))
        if not host:
            raise ValueError(
                "transfer engine has no segment; initialize it before "
                "constructing LiveKVRegistry"
            )
        return f"{host}:{port}"

    @property
    def num_planes(self) -> int:
        return len(self.plane_bases)

    def register(self) -> None:
        """Register every KV plane and state tensor; safe to call twice.

        The whole KV tensor is registered as one region. Ascend HIXL rejects
        per-plane registrations whose base address is not aligned to its
        internal granularity, while a region covering the full allocation is
        accepted; transfer ranges may still target any plane inside it.
        """
        if self._registered:
            return
        raw = [(int(self.kv_cache.data_ptr()), int(self.kv_cache.nbytes))]
        for spec in self.layout.state_specs:
            tensor = self.state_tensors[spec.name]
            raw.append((int(tensor.data_ptr()), int(tensor.nbytes)))
        regions = merge_registration_segments(raw)
        self.te.register(
            [ptr for ptr, _ in regions], [size for _, size in regions]
        )
        self._registered = True

    def block_segments(self, block_id: int) -> tuple[tuple[int, int], ...]:
        base = int(self.kv_cache.data_ptr())
        return self.layout.block_segments(block_id, base)

    def state_segments(self, state_slot: int) -> tuple[tuple[int, int], ...]:
        return self.layout.state_segments(state_slot, list(self.state_bases))

    def agent_metadata(self) -> AgentMetadata:
        return AgentMetadata(
            segment=self.segment,
            planes_base=self.plane_bases,
            block_stride=self.block_stride,
            block_bytes=self.block_bytes,
            fingerprint=self.layout.fingerprint,
            engine_id=self.engine_id,
            state_bases=self.state_bases,
            state_bytes=self.state_bytes,
            generation=self.generation,
        )
