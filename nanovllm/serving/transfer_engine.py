"""Lazy wrapper around the Mooncake TransferEngine (TE).

Importing this module never imports ``mooncake``.  The dependency is loaded the
first time an engine is created or used, so plain inference keeps working on
machines without Mooncake installed.  A process-wide engine is shared by KV
pooling and P/D handoff, and every memory region is registered at most once per
``(ptr, nbytes)`` pair.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

LOGGER = logging.getLogger(__name__)

DEFAULT_METADATA = "P2PHANDSHAKE"
DEFAULT_PROTOCOL = "tcp"

_MISSING_HINT = (
    "Mooncake TransferEngine is not available: failed to import "
    "'mooncake.engine'. Install a wheel that ships the transfer engine "
    "(for example mooncake-transfer-engine) before enabling P/D transfer."
)


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _positive_int(value: Any, name: str) -> int:
    value = _non_negative_int(value, name)
    if value == 0:
        raise ValueError(f"{name} must be positive")
    return value


def _import_mooncake_engine() -> Any:
    try:
        from mooncake import engine as mooncake_engine
    except Exception as exc:
        raise RuntimeError(_MISSING_HINT) from exc
    return mooncake_engine


def _load_engine_class() -> Any:
    return _import_mooncake_engine().TransferEngine


@dataclass(frozen=True)
class PullRange:
    """One source/destination pair for a single TE Read.

    ``src`` lives in the remote (prefill) address space and ``dst`` in the
    local (decode) address space.  ``kind`` is ``"block"`` for one KV block
    plane or ``"state"`` for a recurrent state slot.
    """

    src: int
    dst: int
    length: int
    kind: str = "block"

    def __post_init__(self):
        _non_negative_int(self.src, "PullRange.src")
        _non_negative_int(self.dst, "PullRange.dst")
        _positive_int(self.length, "PullRange.length")
        if not isinstance(self.kind, str) or not self.kind:
            raise ValueError("PullRange.kind must be a non-empty string")


class MooncakeTE:
    """Thin lifecycle wrapper around ``mooncake.engine.TransferEngine``.

    The wrapper owns registration bookkeeping and can be built around an
    injected engine object, which keeps tests free of the Mooncake runtime.
    """

    def __init__(
        self,
        host: str,
        device: str = "",
        metadata: str = DEFAULT_METADATA,
        protocol: str = DEFAULT_PROTOCOL,
        *,
        engine: Any | None = None,
        notify_factory: Callable[[str, str], Any] | None = None,
        read_opcode: Any | None = None,
    ):
        if not isinstance(host, str):
            raise TypeError("host must be a string")
        self.host = host
        self.device = device or ""
        self.metadata = metadata
        self.protocol = protocol
        self._engine = engine
        self._notify_factory = notify_factory
        self._read_opcode = read_opcode
        self._registered: list[tuple[int, int]] = []
        self._registered_keys: set[tuple[int, int]] = set()
        self._lock = threading.RLock()
        self.rpc_port = -1
        self.segment = ""
        self.generation = 0

    @property
    def engine(self) -> Any:
        return self._require_engine()

    @property
    def registered(self) -> tuple[tuple[int, int], ...]:
        with self._lock:
            return tuple(self._registered)

    def initialize(self) -> MooncakeTE:
        """Create (or adopt) the engine and publish ``segment``/``generation``."""
        with self._lock:
            if self._engine is None:
                engine_cls = _load_engine_class()
                engine = engine_cls()
                ret = int(engine.initialize(
                    self.host,
                    self.metadata,
                    self.protocol,
                    self.device,
                ))
                if ret != 0:
                    raise RuntimeError(
                        "TransferEngine initialization failed with "
                        f"ret={ret} (host={self.host!r}, "
                        f"metadata={self.metadata!r}, "
                        f"protocol={self.protocol!r}, device={self.device!r})"
                    )
                self._engine = engine
            elif self.segment:
                return self

            self.rpc_port = _rpc_port(self._engine)
            self.segment = f"{self.host}:{self.rpc_port}"
            self.generation = uuid.uuid4().int & ((1 << 63) - 1)
            return self

    def register(self, ptrs: Sequence[int], sizes: Sequence[int]) -> None:
        """Register memory ranges, skipping ``(ptr, nbytes)`` already seen."""
        engine = self._require_engine()
        ptrs = list(ptrs)
        sizes = list(sizes)
        if len(ptrs) != len(sizes):
            raise ValueError(
                "register requires matching lengths, got "
                f"{len(ptrs)} pointers and {len(sizes)} sizes"
            )
        with self._lock:
            for ptr, size in zip(ptrs, sizes):
                ptr = _non_negative_int(ptr, "register ptr")
                size = _positive_int(size, "register size")
                key = (ptr, size)
                if key in self._registered_keys:
                    continue
                ret = int(engine.register_memory(ptr, size))
                if ret != 0:
                    raise RuntimeError(
                        f"register_memory({ptr:#x}, {size}) failed with ret={ret}"
                    )
                self._registered.append(key)
                self._registered_keys.add(key)

    def read_with_notify(
        self,
        segment: str,
        ranges: Sequence[PullRange],
        notify: Any = None,
    ) -> int:
        """Issue one batched Read from ``segment`` and attach a completion notify."""
        engine = self._require_engine()
        if not isinstance(segment, str) or not segment:
            raise ValueError("segment must be a non-empty string")
        ranges = list(ranges)
        for item in ranges:
            if not isinstance(item, PullRange):
                raise TypeError("ranges must contain PullRange instances")
        if not ranges:
            return 0

        notify = self._coerce_notify(notify)
        opcode = self._read_opcode
        if opcode is None:
            opcode = _import_mooncake_engine().TransferOpcode.Read
        ret = int(engine.batch_transfer_sync(
            segment,
            [item.dst for item in ranges],
            [item.src for item in ranges],
            [item.length for item in ranges],
            opcode,
            notify,
        ))
        if ret < 0:
            raise RuntimeError(f"batch_transfer_sync failed with ret={ret}")
        return ret

    def get_notifies(self) -> list[Any]:
        """Return pending TE completion notifications."""
        engine = self._require_engine()
        getter = getattr(engine, "get_notifies", None)
        if not callable(getter):
            raise TypeError(
                "the TransferEngine does not expose get_notifies(); "
                "completion notifications are unavailable"
            )
        return list(getter())

    def close(self) -> None:
        """Unregister owned memory ranges and release the engine handle."""
        with self._lock:
            engine = self._engine
            if engine is None:
                return
            for ptr, _ in self._registered:
                try:
                    engine.unregister_memory(ptr)
                except Exception:
                    LOGGER.debug("unregister_memory(%#x) failed", ptr, exc_info=True)
            self._registered.clear()
            self._registered_keys.clear()
            closer = getattr(engine, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:
                    LOGGER.debug("TransferEngine.close() failed", exc_info=True)
            self._engine = None
            self.segment = ""
            self.rpc_port = -1
            self.generation = 0

    def _require_engine(self) -> Any:
        if self._engine is None:
            raise RuntimeError(
                "TransferEngine is not initialized; call initialize() or use "
                "get_transfer_engine() first"
            )
        return self._engine

    def _coerce_notify(self, notify: Any) -> Any:
        if notify is None:
            return None
        if isinstance(notify, (tuple, list)):
            if len(notify) != 2:
                raise ValueError(
                    "notify tuples must be (name, message), got "
                    f"{len(notify)} items"
                )
            name, message = str(notify[0]), str(notify[1])
            if self._notify_factory is not None:
                return self._notify_factory(name, message)
            notify_cls = _import_mooncake_engine().TransferNotify
            return notify_cls(name, message)
        return notify


def _rpc_port(engine: Any) -> int:
    getter = getattr(engine, "get_rpc_port", None)
    if callable(getter):
        return int(getter())
    return int(getattr(engine, "rpc_port", -1))


_transfer_engine: MooncakeTE | None = None
_transfer_engine_lock = threading.Lock()


def get_transfer_engine(
    host: str,
    device: str = "",
    metadata: str = DEFAULT_METADATA,
    protocol: str = DEFAULT_PROTOCOL,
) -> MooncakeTE:
    """Return the process-wide TE, creating and initializing it on first use."""
    global _transfer_engine
    if _transfer_engine is not None:
        return _transfer_engine
    with _transfer_engine_lock:
        if _transfer_engine is not None:
            return _transfer_engine
        engine = MooncakeTE(
            host=host,
            device=device,
            metadata=metadata,
            protocol=protocol,
        )
        engine.initialize()
        _transfer_engine = engine
        return engine


def reset_transfer_engine() -> None:
    """Test helper: drop the singleton without closing an injected engine."""
    global _transfer_engine
    with _transfer_engine_lock:
        _transfer_engine = None
