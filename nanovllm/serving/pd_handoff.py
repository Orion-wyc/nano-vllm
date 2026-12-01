"""P/D handoff payloads carried in ``kv_transfer_params``.

Prefill does not publish a manifest.  It returns everything Decode needs to
pull KV directly with the transfer engine: the remote segment, the per-plane
base addresses, the pinned block ids and a layout fingerprint.  The dataclasses
here own serialization and fingerprint checks; they never import Mooncake.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

NOTIFY_TYPE = "pd_pull_done"

_AGENT_FIELDS = frozenset(
    {
        "engine_id",
        "segment",
        "planes_base",
        "block_stride",
        "block_bytes",
        "state_bases",
        "state_bytes",
        "fingerprint",
        "layout_fingerprint",
        "generation",
    }
)
_HANDOFF_FIELDS = frozenset(
    {
        "transfer_id",
        "remote_request_id",
        "token_ids",
        "num_prompt_tokens",
        "first_token",
        "eos_token_id",
        "block_size",
        "remote_block_ids",
        "remote_state_id",
        "state_bytes",
        "target_segment",
        "target_generation",
        "layout_version",
        "agent_metadata",
    }
)


def _require_str(value: Any, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    if not allow_empty and not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got bool")
    if isinstance(value, str):
        try:
            value = int(value, 0)
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _int_tuple(values: Any, name: str, *, minimum: int = 0) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of integers")
    return tuple(_require_int(value, f"{name}[]", minimum=minimum) for value in values)


def _int_list(values: Any, name: str, *, minimum: int = 0) -> list[int]:
    return list(_int_tuple(values, name, minimum=minimum))


def _known(data: Mapping[str, Any], allowed: frozenset[str]) -> dict[str, Any]:
    return {key: value for key, value in data.items() if key in allowed}


@dataclass(frozen=True)
class AgentMetadata:
    """Remote TE addressing information for one prefill worker.

    ``planes_base`` holds one base address per ``(kv, layer)`` plane, in the
    same order as :meth:`KVLayout.block_segments`.  ``state_bases`` holds one
    base address per state tensor and ``state_bytes`` is the total number of
    bytes in one state slot.
    """

    segment: str
    planes_base: tuple[int, ...]
    block_stride: int
    block_bytes: int
    fingerprint: str
    engine_id: str = ""
    state_bases: tuple[int, ...] = ()
    state_bytes: int = 0
    generation: int = 0

    def __post_init__(self):
        _require_str(self.segment, "agent_metadata.segment")
        object.__setattr__(
            self,
            "planes_base",
            _int_tuple(self.planes_base, "agent_metadata.planes_base"),
        )
        object.__setattr__(
            self,
            "state_bases",
            _int_tuple(self.state_bases, "agent_metadata.state_bases"),
        )
        object.__setattr__(
            self,
            "engine_id",
            _require_str(self.engine_id, "agent_metadata.engine_id", allow_empty=True),
        )
        object.__setattr__(
            self,
            "fingerprint",
            _require_str(self.fingerprint, "agent_metadata.fingerprint"),
        )
        object.__setattr__(
            self,
            "block_stride",
            _require_int(
                self.block_stride, "agent_metadata.block_stride", minimum=1
            ),
        )
        object.__setattr__(
            self,
            "block_bytes",
            _require_int(
                self.block_bytes, "agent_metadata.block_bytes", minimum=1
            ),
        )
        if self.block_bytes > self.block_stride:
            raise ValueError(
                "agent_metadata.block_bytes must not exceed block_stride, got "
                f"{self.block_bytes} > {self.block_stride}"
            )
        object.__setattr__(
            self,
            "state_bytes",
            _require_int(
                self.state_bytes, "agent_metadata.state_bytes", minimum=0
            ),
        )
        object.__setattr__(
            self,
            "generation",
            _require_int(
                self.generation, "agent_metadata.generation", minimum=0
            ),
        )
        if not self.planes_base:
            raise ValueError("agent_metadata.planes_base must not be empty")
        if self.state_bytes == 0 and self.state_bases:
            raise ValueError(
                "agent_metadata.state_bases requires state_bytes > 0"
            )
        if self.state_bytes > 0 and not self.state_bases:
            raise ValueError(
                "agent_metadata.state_bytes requires at least one state base"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "segment": self.segment,
            "planes_base": list(self.planes_base),
            "block_stride": self.block_stride,
            "block_bytes": self.block_bytes,
            "state_bases": list(self.state_bases),
            "state_bytes": self.state_bytes,
            "fingerprint": self.fingerprint,
            "generation": self.generation,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AgentMetadata:
        if not isinstance(data, Mapping):
            raise TypeError("agent_metadata must be a JSON object")
        raw = _known(data, _AGENT_FIELDS)
        if "fingerprint" not in raw and "layout_fingerprint" in raw:
            raw["fingerprint"] = raw.pop("layout_fingerprint")
        raw.pop("layout_fingerprint", None)
        return cls(**raw)


@dataclass
class PDHandoff:
    """Everything Decode needs to pull one prefill result."""

    transfer_id: str
    remote_request_id: str
    token_ids: list[int]
    num_prompt_tokens: int
    first_token: int
    eos_token_id: int
    block_size: int
    remote_block_ids: list[int]
    remote_state_id: int
    state_bytes: int
    target_segment: str
    target_generation: int
    layout_version: str
    agent_metadata: AgentMetadata

    def __post_init__(self):
        self.transfer_id = _require_str(self.transfer_id, "transfer_id")
        self.remote_request_id = _require_str(
            self.remote_request_id, "remote_request_id"
        )
        self.token_ids = _int_list(self.token_ids, "token_ids")
        if not self.token_ids:
            raise ValueError("token_ids must not be empty")
        self.num_prompt_tokens = _require_int(
            self.num_prompt_tokens, "num_prompt_tokens", minimum=1
        )
        if self.num_prompt_tokens > len(self.token_ids):
            raise ValueError(
                "num_prompt_tokens exceeds token_ids length: "
                f"{self.num_prompt_tokens} > {len(self.token_ids)}"
            )
        self.first_token = _require_int(
            self.first_token, "first_token", minimum=-1
        )
        self.eos_token_id = _require_int(
            self.eos_token_id, "eos_token_id", minimum=-1
        )
        self.block_size = _require_int(self.block_size, "block_size", minimum=1)
        self.remote_block_ids = _int_list(
            self.remote_block_ids, "remote_block_ids"
        )
        self.remote_state_id = _require_int(
            self.remote_state_id, "remote_state_id", minimum=-1
        )
        self.state_bytes = _require_int(self.state_bytes, "state_bytes", minimum=0)
        self.target_segment = _require_str(self.target_segment, "target_segment")
        self.target_generation = _require_int(
            self.target_generation, "target_generation", minimum=0
        )
        self.layout_version = _require_str(self.layout_version, "layout_version")
        if not isinstance(self.agent_metadata, AgentMetadata):
            raise TypeError("agent_metadata must be an AgentMetadata instance")
        if self.layout_version != self.agent_metadata.fingerprint:
            raise ValueError(
                "layout_version does not match agent_metadata.fingerprint"
            )
        if self.target_segment != self.agent_metadata.segment:
            raise ValueError(
                "target_segment does not match agent_metadata.segment"
            )
        if self.target_generation != self.agent_metadata.generation:
            raise ValueError(
                "target_generation does not match agent_metadata.generation"
            )
        if self.state_bytes != self.agent_metadata.state_bytes:
            raise ValueError(
                "state_bytes does not match agent_metadata.state_bytes"
            )
        if self.state_bytes == 0 and self.remote_state_id >= 0:
            raise ValueError(
                "remote_state_id requires state_bytes > 0"
            )
        if self.state_bytes > 0 and self.remote_state_id < 0:
            raise ValueError(
                "state_bytes > 0 requires a non-negative remote_state_id"
            )

    @property
    def state_required(self) -> bool:
        return self.state_bytes > 0

    @property
    def num_blocks(self) -> int:
        return len(self.remote_block_ids)

    def validate_fingerprint(self, expected: str) -> None:
        """Raise ``ValueError`` when this handoff targets another layout."""
        expected = _require_str(expected, "expected fingerprint")
        if self.layout_version != expected:
            raise ValueError(
                "layout fingerprint mismatch: "
                f"remote={self.layout_version!r}, local={expected!r}"
            )
        if self.agent_metadata.fingerprint != expected:
            raise ValueError(
                "agent_metadata fingerprint mismatch: "
                f"remote={self.agent_metadata.fingerprint!r}, "
                f"local={expected!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "transfer_id": self.transfer_id,
            "remote_request_id": self.remote_request_id,
            "token_ids": list(self.token_ids),
            "num_prompt_tokens": self.num_prompt_tokens,
            "first_token": self.first_token,
            "eos_token_id": self.eos_token_id,
            "block_size": self.block_size,
            "remote_block_ids": list(self.remote_block_ids),
            "remote_state_id": self.remote_state_id,
            "state_bytes": self.state_bytes,
            "target_segment": self.target_segment,
            "target_generation": self.target_generation,
            "layout_version": self.layout_version,
            "agent_metadata": self.agent_metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PDHandoff:
        if not isinstance(data, Mapping):
            raise TypeError("kv_transfer_params must be a JSON object")
        raw = _known(data, _HANDOFF_FIELDS)
        agent = raw.get("agent_metadata")
        if agent is None:
            raise ValueError("kv_transfer_params is missing agent_metadata")
        if not isinstance(agent, AgentMetadata):
            raw["agent_metadata"] = AgentMetadata.from_dict(agent)
        return cls(**raw)

    def to_params(self) -> dict[str, Any]:
        """Shape expected by ``kv_transfer_params`` in the worker response."""
        data = self.to_dict()
        data["do_remote_prefill"] = True
        return data

    def to_json(self) -> str:
        return json.dumps(
            self.to_params(),
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def to_json_bytes(self) -> bytes:
        return self.to_json().encode("utf-8")

    @classmethod
    def from_json(cls, data: str | bytes) -> PDHandoff:
        if isinstance(data, (bytes, bytearray)):
            data = bytes(data).decode("utf-8")
        if not isinstance(data, str):
            raise TypeError("handoff JSON must be str or bytes")
        try:
            payload = json.loads(data)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid handoff JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise TypeError("handoff JSON must contain an object")
        return cls.from_dict(payload)

    @classmethod
    def from_json_bytes(cls, data: bytes) -> PDHandoff:
        return cls.from_json(data)


def build_pull_notify(handoff: PDHandoff, *, nbytes: int, status: str = "ok") -> str:
    """Build the ``pd_pull_done`` message sent by Decode after a pull."""
    payload = {
        "type": NOTIFY_TYPE,
        "request_id": handoff.remote_request_id,
        "transfer_id": handoff.transfer_id,
        "status": status,
        "bytes": _require_int(nbytes, "notify bytes", minimum=0),
        "layout_version": handoff.layout_version,
        "generation": handoff.target_generation,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def parse_pull_notify(message: Any) -> dict[str, Any] | None:
    """Normalize a TE notify object, payload string or mapping."""
    raw = getattr(message, "msg", message)
    if isinstance(raw, (bytes, bytearray)):
        raw = bytes(raw).decode("utf-8", "replace")
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            return {"type": NOTIFY_TYPE, "request_id": text, "status": "ok"}
    if not isinstance(raw, Mapping):
        return None
    return dict(raw)
