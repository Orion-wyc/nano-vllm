"""KV cache layout contract shared by the worker, transfer engine and KV pool.

The nano KV cache is a dense tensor shaped ``[2, layers, blocks, block_size,
heads, dim]``.  Every block is therefore made of ``2 * layers`` segments, one
per ``(kv, layer)`` plane, each ``block_size * heads * dim * itemsize`` bytes.
Segment offsets are derived from the tensor strides so that a block can be
registered with a transfer engine as a list of disjoint ranges.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

Segment = tuple[int, int]

_FINGERPRINT_VERSION = 1
_KV_PLANES = 2


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


@dataclass(frozen=True)
class StateSpec:
    """One recurrent state tensor, sliced by its first (slot) dimension."""

    name: str
    shape: tuple[int, ...]
    dtype_itemsize: int
    num_slots: int
    stride_bytes: int

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("state spec name must be a non-empty string")
        shape = tuple(self.shape)
        if not shape:
            raise ValueError(f"state spec {self.name!r} shape must not be empty")
        for dim in shape:
            _positive_int(dim, f"state spec {self.name!r} dimension")
        _positive_int(self.dtype_itemsize, f"state spec {self.name!r} dtype_itemsize")
        _positive_int(self.num_slots, f"state spec {self.name!r} num_slots")
        _positive_int(self.stride_bytes, f"state spec {self.name!r} stride_bytes")
        object.__setattr__(self, "shape", shape)


@dataclass(frozen=True)
class KVLayout:
    """Byte layout of one worker's KV cache and recurrent state caches.

    ``fingerprint`` is derived from the fields above, so P and D workers can
    compare it without exchanging tensor addresses.
    """

    scope: str
    block_size: int
    num_kv_layers: int
    num_kv_heads: int
    head_dim: int
    dtype_itemsize: int
    num_blocks: int
    num_state_slots: int
    state_specs: tuple[StateSpec, ...] = ()
    fingerprint: str = ""

    def __post_init__(self):
        if not isinstance(self.scope, str) or not self.scope:
            raise ValueError("scope must be a non-empty string")
        _positive_int(self.block_size, "block_size")
        _positive_int(self.num_kv_layers, "num_kv_layers")
        _positive_int(self.num_kv_heads, "num_kv_heads")
        _positive_int(self.head_dim, "head_dim")
        _positive_int(self.dtype_itemsize, "dtype_itemsize")
        _positive_int(self.num_blocks, "num_blocks")
        _non_negative_int(self.num_state_slots, "num_state_slots")

        specs = tuple(self.state_specs)
        for spec in specs:
            if not isinstance(spec, StateSpec):
                raise TypeError("state_specs must contain StateSpec instances")
        names = [spec.name for spec in specs]
        if len(set(names)) != len(names):
            raise ValueError("state spec names must be unique")
        if specs:
            if self.num_state_slots <= 0:
                raise ValueError("state_specs require num_state_slots > 0")
            for spec in specs:
                if spec.num_slots != self.num_state_slots:
                    raise ValueError(
                        f"state spec {spec.name!r} has {spec.num_slots} slots, "
                        f"expected {self.num_state_slots}"
                    )
        elif self.num_state_slots != 0:
            raise ValueError("num_state_slots requires matching state_specs")
        object.__setattr__(self, "state_specs", specs)

        expected = self._compute_fingerprint()
        if not self.fingerprint:
            object.__setattr__(self, "fingerprint", expected)
        elif self.fingerprint != expected:
            raise ValueError("fingerprint does not match layout fields")

    @property
    def num_planes(self) -> int:
        return _KV_PLANES * self.num_kv_layers

    @property
    def plane_bytes(self) -> int:
        return (
            self.block_size
            * self.num_kv_heads
            * self.head_dim
            * self.dtype_itemsize
        )

    @property
    def layer_stride(self) -> int:
        return self.num_blocks * self.plane_bytes

    @property
    def kv_stride(self) -> int:
        return self.num_kv_layers * self.layer_stride

    def block_segments(self, block_id: int, base_ptr: int) -> tuple[Segment, ...]:
        """Return ``(ptr, nbytes)`` for every ``(kv, layer)`` plane of a block."""
        _non_negative_int(base_ptr, "base_ptr")
        if (
            isinstance(block_id, bool)
            or not isinstance(block_id, int)
            or not 0 <= block_id < self.num_blocks
        ):
            raise ValueError(
                f"block_id must be in [0, {self.num_blocks}), got {block_id!r}"
            )
        segments = []
        for kv in range(_KV_PLANES):
            for layer in range(self.num_kv_layers):
                offset = (
                    kv * self.kv_stride
                    + layer * self.layer_stride
                    + block_id * self.plane_bytes
                )
                segments.append((base_ptr + offset, self.plane_bytes))
        return tuple(segments)

    def state_segments(
        self, state_slot: int, bases: Mapping[str, int] | Sequence[int]
    ) -> tuple[Segment, ...]:
        """Return one ``(ptr, nbytes)`` segment per state spec for a slot."""
        if (
            isinstance(state_slot, bool)
            or not isinstance(state_slot, int)
            or not 0 <= state_slot < self.num_state_slots
        ):
            raise ValueError(
                f"state_slot must be in [0, {self.num_state_slots}), "
                f"got {state_slot!r}"
            )
        if isinstance(bases, Mapping):
            pointers = []
            for spec in self.state_specs:
                if spec.name not in bases:
                    raise ValueError(f"missing base pointer for state {spec.name!r}")
                pointers.append(bases[spec.name])
        elif isinstance(bases, Sequence) and not isinstance(bases, (str, bytes)):
            if len(bases) != len(self.state_specs):
                raise ValueError(
                    f"expected {len(self.state_specs)} base pointers, "
                    f"got {len(bases)}"
                )
            pointers = list(bases)
        else:
            raise TypeError("bases must be a mapping or a sequence of pointers")

        segments = []
        for spec, base in zip(self.state_specs, pointers):
            _non_negative_int(base, f"base pointer for {spec.name!r}")
            segments.append((base + state_slot * spec.stride_bytes, spec.stride_bytes))
        return tuple(segments)

    def _compute_fingerprint(self) -> str:
        payload = {
            "version": _FINGERPRINT_VERSION,
            "scope": self.scope,
            "block_size": self.block_size,
            "num_kv_layers": self.num_kv_layers,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "dtype_itemsize": self.dtype_itemsize,
            "block_stride": self.plane_bytes,
            "state_specs": [
                {
                    "name": spec.name,
                    "shape": list(spec.shape),
                    "dtype_itemsize": spec.dtype_itemsize,
                    "num_slots": spec.num_slots,
                    "stride_bytes": spec.stride_bytes,
                }
                for spec in sorted(self.state_specs, key=lambda item: item.name)
            ],
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @classmethod
    def from_tensors(
        cls,
        kv_cache: torch.Tensor,
        state_tensors: (
            Mapping[str, torch.Tensor] | Sequence[tuple[str, torch.Tensor]]
        ),
        scope: str,
    ) -> KVLayout:
        """Build a layout from real tensors, validating shape and strides."""
        if not isinstance(kv_cache, torch.Tensor):
            raise TypeError("kv_cache must be a torch.Tensor")
        if kv_cache.dim() != 6:
            raise ValueError(
                "kv_cache must have shape [2, layers, blocks, block_size, "
                f"heads, dim], got {tuple(kv_cache.shape)}"
            )
        planes, layers, blocks, block_size, heads, dim = (
            int(size) for size in kv_cache.shape
        )
        if planes != _KV_PLANES:
            raise ValueError(
                f"kv_cache first dimension must be {_KV_PLANES}, got {planes}"
            )
        _positive_int(block_size, "block_size")
        _positive_int(layers, "num_kv_layers")
        _positive_int(heads, "num_kv_heads")
        _positive_int(dim, "head_dim")
        _positive_int(blocks, "num_blocks")

        itemsize = kv_cache.element_size()
        if (
            kv_cache.stride(5) != 1
            or kv_cache.stride(4) != dim
            or kv_cache.stride(3) != heads * dim
        ):
            raise ValueError(
                "kv_cache planes must be tightly packed over "
                "(block_size, heads, dim)"
            )
        plane_bytes = block_size * heads * dim * itemsize
        expected_strides = (
            plane_bytes,  # block stride
            blocks * plane_bytes,  # layer stride
            layers * blocks * plane_bytes,  # kv stride
        )
        actual_strides = (
            kv_cache.stride(2) * itemsize,
            kv_cache.stride(1) * itemsize,
            kv_cache.stride(0) * itemsize,
        )
        if actual_strides != expected_strides:
            raise ValueError(
                "kv_cache strides do not match a dense layout: expected "
                f"(block, layer, kv) = {expected_strides}, "
                f"got {actual_strides}"
            )

        base_ptr = kv_cache.data_ptr()
        for kv in range(_KV_PLANES):
            for layer in range(layers):
                offset = kv * expected_strides[2] + layer * expected_strides[1]
                actual = kv_cache[kv, layer, 0].data_ptr() - base_ptr
                if actual != offset:
                    raise ValueError(
                        f"kv_cache plane ({kv}, {layer}) starts at {actual}, "
                        f"expected {offset}"
                    )

        specs, num_slots = _state_specs_from_tensors(state_tensors)
        return cls(
            scope=scope,
            block_size=block_size,
            num_kv_layers=layers,
            num_kv_heads=heads,
            head_dim=dim,
            dtype_itemsize=itemsize,
            num_blocks=blocks,
            num_state_slots=num_slots,
            state_specs=specs,
        )


def _state_specs_from_tensors(
    state_tensors: (
        Mapping[str, torch.Tensor] | Sequence[tuple[str, torch.Tensor]]
    ),
) -> tuple[tuple[StateSpec, ...], int]:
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

    specs: list[StateSpec] = []
    num_slots: int | None = None
    for name, tensor in items:
        if not isinstance(name, str) or not name:
            raise ValueError("state tensor names must be non-empty strings")
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"state tensor {name!r} must be a torch.Tensor")
        if tensor.dim() < 2:
            raise ValueError(
                f"state tensor {name!r} must have a slot dimension plus "
                "at least one value dimension"
            )
        for size in tensor.shape:
            _positive_int(int(size), f"state tensor {name!r} dimension")
        shape = tuple(int(size) for size in tensor.shape[1:])
        itemsize = tensor.element_size()
        slot_bytes = math.prod(shape) * itemsize
        if not tensor[0].is_contiguous() or tensor.stride(0) * itemsize != slot_bytes:
            raise ValueError(
                f"state tensor {name!r} must be tightly packed per slot"
            )
        slots = int(tensor.shape[0])
        if num_slots is None:
            num_slots = slots
        elif slots != num_slots:
            raise ValueError(
                f"state tensor {name!r} has {slots} slots, expected {num_slots}"
            )
        specs.append(
            StateSpec(
                name=name,
                shape=shape,
                dtype_itemsize=itemsize,
                num_slots=slots,
                stride_bytes=slot_bytes,
            )
        )
    return tuple(specs), num_slots or 0
