"""Mooncake Store backed KV pool data plane.

The pool stores one object per ``(request, block/state)`` key.  An object is
made of several disjoint registered-memory segments in ``(kv, layer)`` order,
so the data plane uses the multi-buffer Store APIs instead of copying through
Python bytes:

``batch_is_exist`` / ``batch_put_from_multi_buffers`` /
``batch_get_into_multi_buffers``.

The Mooncake extension is imported lazily in :meth:`MooncakePoolClient.setup`,
so importing this module never requires the wheel to be installed.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

LOGGER = logging.getLogger(__name__)

Segment = tuple[int, int]

# Mooncake error code used when a put races with another writer.  For a
# content-addressed KV cache this is an idempotent success.
OBJECT_ALREADY_EXISTS = -705

_DEFAULT_MAX_BATCH_KEYS = 256
_DEFAULT_MASTER = "127.0.0.1:50051"
_DEFAULT_METADATA = "P2PHANDSHAKE"
_DEFAULT_PROTOCOL = "tcp"
_DEFAULT_GLOBAL_SEGMENT_SIZE = 1024**3
_DEFAULT_LOCAL_BUFFER_SIZE = 256 * 1024**2
_DEFAULT_TENANT = "default"
_LOCAL_HOSTNAME = "127.0.0.1"


def _load_store_class():
    """Import the Mooncake engine lazily so this module stays import-safe."""
    from mooncake.store import MooncakeDistributedStore

    return MooncakeDistributedStore


def _cfg(config: Any, name: str, default: Any) -> Any:
    if config is None:
        return default
    if isinstance(config, Mapping):
        value = config.get(name, default)
    else:
        value = getattr(config, name, default)
    return default if value is None else value


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _validate_segment(segment: Any) -> Segment:
    if not isinstance(segment, Sequence) or isinstance(segment, (str, bytes)):
        raise TypeError("segment must be a (ptr, nbytes) pair")
    if len(segment) != 2:
        raise ValueError(f"segment must have two fields, got {len(segment)}")
    ptr, nbytes = segment
    if isinstance(ptr, bool) or not isinstance(ptr, int) or ptr < 0:
        raise ValueError(f"segment pointer must be a non-negative int, got {ptr!r}")
    if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes <= 0:
        raise ValueError(f"segment nbytes must be a positive int, got {nbytes!r}")
    return int(ptr), int(nbytes)


def _validate_item_fields(key: Any, segments: Any) -> tuple[str, tuple[Segment, ...]]:
    if not isinstance(key, str) or not key:
        raise ValueError("pool item key must be a non-empty string")
    if not isinstance(segments, Sequence) or isinstance(segments, (str, bytes)):
        raise TypeError("pool item segments must be a sequence of (ptr, nbytes)")
    normalized = tuple(_validate_segment(segment) for segment in segments)
    if not normalized:
        raise ValueError("pool item must contain at least one segment")
    return key, normalized


@dataclass(frozen=True)
class PutItem:
    """One pool object to upload, stored as an ordered list of segments."""

    key: str
    segments: tuple[Segment, ...]

    def __post_init__(self):
        key, segments = _validate_item_fields(self.key, self.segments)
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "segments", segments)

    @property
    def total_bytes(self) -> int:
        return sum(nbytes for _, nbytes in self.segments)


@dataclass(frozen=True)
class GetItem:
    """One pool object to download into an ordered list of segments."""

    key: str
    segments: tuple[Segment, ...]

    def __post_init__(self):
        key, segments = _validate_item_fields(self.key, self.segments)
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "segments", segments)

    @property
    def total_bytes(self) -> int:
        return sum(nbytes for _, nbytes in self.segments)


@runtime_checkable
class PoolClient(Protocol):
    """Data plane surface used by workers and tests.

    Implementations return one boolean per requested key/item and never raise
    for a data-plane miss.  ``setup``/``register_buffers`` may raise because
    they are startup operations.
    """

    def setup(self) -> None: ...

    def register_buffers(self, segments: Iterable[Segment]) -> None: ...

    def exists(self, keys: Sequence[str]) -> list[bool]: ...

    def put(self, items: Sequence[PutItem]) -> list[bool]: ...

    def get(self, items: Sequence[GetItem]) -> list[bool]: ...

    def close(self) -> None: ...


class MooncakePoolClient:
    """Synchronous Mooncake Store wrapper for pooled KV objects.

    ``config`` may be a :class:`~nanovllm.serving.kv_transfer_config.PoolConfig`
    or any object/dict exposing a subset of ``max_batch_keys`` and the Mooncake
    connection fields (``master``, ``metadata``, ``protocol``,
    ``global_segment_size``, ``local_buffer_size``, ``tenant``).  An already
    configured ``store`` may be injected, which is what tests do; in that case
    :meth:`setup` only marks the client ready.
    """

    def __init__(self, config: Any, store: Any | None = None):
        self._config = config
        self._store = store
        self._injected_store = store is not None
        self._ready = store is not None
        self._setup_lock = threading.Lock()
        self._registered: set[Segment] = set()
        self._put_config: Any | None = None

    @property
    def config(self) -> Any:
        return self._config

    @property
    def max_batch_keys(self) -> int:
        value = _cfg(self._config, "max_batch_keys", _DEFAULT_MAX_BATCH_KEYS)
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return _DEFAULT_MAX_BATCH_KEYS
        return max(1, parsed)

    def setup(self) -> None:
        with self._setup_lock:
            if self._ready:
                return
            if self._injected_store:
                self._ready = True
                return

            try:
                store_cls = _load_store_class()
            except ImportError as exc:
                raise RuntimeError(
                    "Mooncake Store is not available: failed to import "
                    "'mooncake.store.MooncakeDistributedStore'. Install a "
                    "Mooncake wheel with Store support before enabling the KV pool."
                ) from exc

            try:
                store = store_cls()
            except Exception as exc:
                raise RuntimeError("Failed to create a Mooncake store client") from exc

            config = self._config
            master = _cfg(
                config, "master", _cfg(config, "master_server_addr", _DEFAULT_MASTER)
            )
            metadata = _cfg(config, "metadata", _DEFAULT_METADATA)
            protocol = _cfg(config, "protocol", _DEFAULT_PROTOCOL)
            try:
                ret = store.setup(
                    _cfg(config, "local_hostname", _LOCAL_HOSTNAME),
                    metadata,
                    int(
                        _cfg(
                            config,
                            "global_segment_size",
                            _DEFAULT_GLOBAL_SEGMENT_SIZE,
                        )
                    ),
                    int(
                        _cfg(
                            config,
                            "local_buffer_size",
                            _DEFAULT_LOCAL_BUFFER_SIZE,
                        )
                    ),
                    protocol,
                    _cfg(config, "rdma_devices", ""),
                    master,
                    tenant_id=_cfg(
                        config, "tenant", _cfg(config, "tenant_id", _DEFAULT_TENANT)
                    ),
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Mooncake store setup failed (master={master}, "
                    f"metadata={metadata}, protocol={protocol}). Check that "
                    "mooncake_master is running and reachable."
                ) from exc

            if ret != 0:
                raise RuntimeError(
                    f"Mooncake store setup returned error code {ret} "
                    f"(master={master}, metadata={metadata}, protocol={protocol})"
                )

            self._store = store
            self._ready = True
            self._configure_put()

    def _configure_put(self) -> None:
        """Prefer the writer's own segment for zero-copy puts.

        Without a placement hint the master may allocate some objects on a
        segment mounted by another client. A query-only router with a TCP
        segment cannot accept an Ascend zero-copy transfer, which surfaces as
        ``TRANSFER_FAIL (-800)``.
        """
        try:
            from mooncake.store import ReplicateConfig
        except ImportError:
            return
        try:
            config = ReplicateConfig()
            config.replica_num = 1
            config.prefer_alloc_in_same_node = True
            getter = getattr(self._store, "get_hostname", None)
            segment = getter() if callable(getter) else None
            if segment:
                config.preferred_segment = str(segment)
            self._put_config = config
            LOGGER.info("Mooncake put placement segment: %s", segment)
        except Exception:
            LOGGER.debug("Mooncake ReplicateConfig is unavailable", exc_info=True)

    def _engine(self) -> Any:
        if self._store is None:
            raise RuntimeError(
                "MooncakePoolClient.setup() must be called before using the pool"
            )
        return self._store

    def register_buffers(self, segments: Iterable[Segment]) -> None:
        """Register every unique segment with the Store.

        Registration is a startup operation: a non-zero status raises instead
        of degrading to a miss, because later zero-copy puts/gets would fail.
        """
        store = self._engine()
        for segment in segments:
            normalized = _validate_segment(segment)
            if normalized in self._registered:
                continue
            ret = store.register_buffer(normalized[0], normalized[1])
            code = _as_int(ret)
            if code != 0:
                raise RuntimeError(
                    "Mooncake register_buffer failed for "
                    f"(ptr={normalized[0]}, nbytes={normalized[1]}) "
                    f"with error code {ret}"
                )
            self._registered.add(normalized)

    def exists(self, keys: Sequence[str]) -> list[bool]:
        key_list = list(keys)
        result = [False] * len(key_list)
        if not key_list:
            return result
        store = self._engine()

        for start in self._iter_chunks(len(key_list)):
            chunk = key_list[start : start + self.max_batch_keys]
            try:
                flags = store.batch_is_exist(chunk)
            except Exception:
                LOGGER.warning(
                    "Mooncake batch_is_exist failed for %d keys, treating as misses",
                    len(chunk),
                    exc_info=True,
                )
                continue
            if not flags:
                continue
            for offset in range(min(len(chunk), len(flags))):
                code = _as_int(flags[offset])
                if code is not None and code > 0:
                    result[start + offset] = True
        return result

    def put(self, items: Sequence[PutItem]) -> list[bool]:
        item_list = list(items)
        result = [False] * len(item_list)
        if not item_list:
            return result
        store = self._engine()

        for start in self._iter_chunks(len(item_list)):
            chunk = item_list[start : start + self.max_batch_keys]
            keys = [item.key for item in chunk]
            ptrs = [[ptr for ptr, _ in item.segments] for item in chunk]
            sizes = [[nbytes for _, nbytes in item.segments] for item in chunk]
            try:
                if self._put_config is not None:
                    statuses = store.batch_put_from_multi_buffers(
                        keys, ptrs, sizes, self._put_config
                    )
                else:
                    statuses = store.batch_put_from_multi_buffers(keys, ptrs, sizes)
            except Exception:
                LOGGER.warning(
                    "Mooncake batch_put_from_multi_buffers failed for %d objects",
                    len(chunk),
                    exc_info=True,
                )
                continue
            if not statuses:
                continue
            if len(statuses) != len(chunk):
                LOGGER.warning(
                    "Mooncake put returned %d statuses for %d keys",
                    len(statuses),
                    len(chunk),
                )
            for offset in range(min(len(chunk), len(statuses))):
                code = _as_int(statuses[offset])
                if code == 0 or code == OBJECT_ALREADY_EXISTS:
                    result[start + offset] = True
                else:
                    LOGGER.warning(
                        "Mooncake put failed for key %s: status=%s",
                        chunk[offset].key,
                        statuses[offset],
                    )
        return result

    def get(self, items: Sequence[GetItem]) -> list[bool]:
        item_list = list(items)
        result = [False] * len(item_list)
        if not item_list:
            return result
        store = self._engine()

        for start in self._iter_chunks(len(item_list)):
            chunk = item_list[start : start + self.max_batch_keys]
            keys = [item.key for item in chunk]
            ptrs = [[ptr for ptr, _ in item.segments] for item in chunk]
            sizes = [[nbytes for _, nbytes in item.segments] for item in chunk]
            expected = [item.total_bytes for item in chunk]
            try:
                statuses = store.batch_get_into_multi_buffers(keys, ptrs, sizes)
            except Exception:
                LOGGER.warning(
                    "Mooncake batch_get_into_multi_buffers failed for %d objects",
                    len(chunk),
                    exc_info=True,
                )
                continue
            if not statuses:
                continue
            for offset in range(min(len(chunk), len(statuses))):
                code = _as_int(statuses[offset])
                # ``batch_get_into_multi_buffers`` reports bytes written per
                # key.  A negative code is an error and an incomplete byte
                # count is a short read; both count as misses.
                if code is not None and code >= expected[offset]:
                    result[start + offset] = True
        return result

    def close(self) -> None:
        store = self._store
        self._store = None
        self._ready = False
        self._registered.clear()
        if store is None:
            return
        try:
            store.close()
        except Exception:
            LOGGER.warning("Mooncake store close failed", exc_info=True)

    def _iter_chunks(self, count: int):
        step = self.max_batch_keys
        yield from range(0, count, step)


__all__ = [
    "OBJECT_ALREADY_EXISTS",
    "GetItem",
    "MooncakePoolClient",
    "PoolClient",
    "PutItem",
    "Segment",
]
