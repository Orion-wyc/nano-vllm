"""KV transfer configuration passed to workers.

Workers read exactly one config source: an inline JSON string in
``NANO_KV_TRANSFER_CONFIG`` or a file referenced by
``NANO_KV_TRANSFER_CONFIG_PATH``.  Mooncake connection parameters stay in
``MOONCAKE_CONFIG_PATH`` and are not duplicated here.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ENV_CONFIG = "NANO_KV_TRANSFER_CONFIG"
ENV_CONFIG_PATH = "NANO_KV_TRANSFER_CONFIG_PATH"

CONNECTOR = "NanoMooncakeConnector"
STORE_CONNECTOR = "NanoMooncakeStoreConnector"
CONNECTORS = (CONNECTOR, STORE_CONNECTOR)
ROLES = ("kv_producer", "kv_consumer")
STATE_SNAPSHOTS = ("block", "final", "none")

_TOP_LEVEL_FIELDS = frozenset({"kv_connector", "kv_role", "kv_connector_extra_config"})
_EXTRA_FIELDS = frozenset({"pool", "transfer", "prefix"})
_POOL_FIELDS = frozenset(
    {"enabled", "ttl_s", "replica_num", "max_batch_keys", "register_alignment"}
)
_TRANSFER_FIELDS = frozenset({"notify_timeout_s", "pull_workers", "queue_size"})
_PREFIX_FIELDS = frozenset({"lookahead_tokens", "state_snapshots"})


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean, got {type(value).__name__}")
    return value


def _require_int(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return float(value)


def _as_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    return value


def _reject_unknown(
    data: Mapping[str, Any], allowed: frozenset[str], context: str
) -> None:
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise ValueError(f"unknown field {unknown[0]!r} in {context}")


@dataclass(frozen=True)
class PoolConfig:
    enabled: bool = True
    ttl_s: float = 3600.0
    replica_num: int = 1
    max_batch_keys: int = 256
    register_alignment: int = 2097152

    def __post_init__(self):
        _require_bool(self.enabled, "pool.enabled")
        object.__setattr__(
            self, "ttl_s", _require_positive_number(self.ttl_s, "pool.ttl_s")
        )
        _require_int(self.replica_num, "pool.replica_num", 1)
        _require_int(self.max_batch_keys, "pool.max_batch_keys", 1)
        _require_int(self.register_alignment, "pool.register_alignment", 1)


@dataclass(frozen=True)
class TransferConfig:
    notify_timeout_s: float = 60.0
    pull_workers: int = 8
    queue_size: int = 256

    def __post_init__(self):
        object.__setattr__(
            self,
            "notify_timeout_s",
            _require_positive_number(self.notify_timeout_s, "transfer.notify_timeout_s"),
        )
        _require_int(self.pull_workers, "transfer.pull_workers", 1)
        _require_int(self.queue_size, "transfer.queue_size", 1)


@dataclass(frozen=True)
class PrefixConfig:
    lookahead_tokens: int = 0
    state_snapshots: str = "final"

    def __post_init__(self):
        _require_int(self.lookahead_tokens, "prefix.lookahead_tokens", 0)
        if self.state_snapshots not in STATE_SNAPSHOTS:
            raise ValueError(
                "prefix.state_snapshots must be one of "
                f"{list(STATE_SNAPSHOTS)}, got {self.state_snapshots!r}"
            )


@dataclass(frozen=True)
class KVTransferConfig:
    kv_connector: str = CONNECTOR
    kv_role: str = "kv_producer"
    pool: PoolConfig = field(default_factory=lambda: PoolConfig(enabled=False))
    transfer: TransferConfig = field(default_factory=TransferConfig)
    prefix: PrefixConfig = field(default_factory=PrefixConfig)

    def __post_init__(self):
        if not isinstance(self.kv_connector, str) or self.kv_connector not in CONNECTORS:
            raise ValueError(
                f"kv_connector must be one of {list(CONNECTORS)}, "
                f"got {self.kv_connector!r}"
            )
        if not isinstance(self.kv_role, str) or self.kv_role not in ROLES:
            raise ValueError(
                f"kv_role must be one of {list(ROLES)}, got {self.kv_role!r}"
            )
        expected_types = {
            "pool": PoolConfig,
            "transfer": TransferConfig,
            "prefix": PrefixConfig,
        }
        for name, expected_type in expected_types.items():
            if not isinstance(getattr(self, name), expected_type):
                raise TypeError(f"{name} must be a {expected_type.__name__}")
        if self.pool.enabled and self.kv_connector != STORE_CONNECTOR:
            raise ValueError(
                "pool.enabled requires kv_connector="
                f"{STORE_CONNECTOR!r}, got {self.kv_connector!r}"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> KVTransferConfig:
        data = _as_mapping(data, "kv transfer config")
        _reject_unknown(data, _TOP_LEVEL_FIELDS, "kv transfer config")

        connector = data.get("kv_connector", CONNECTOR)
        role = data.get("kv_role", "kv_producer")
        extra = data.get("kv_connector_extra_config", {})
        if extra is None:
            extra = {}
        extra = _as_mapping(extra, "kv_connector_extra_config")
        _reject_unknown(extra, _EXTRA_FIELDS, "kv_connector_extra_config")

        return cls(
            kv_connector=connector,
            kv_role=role,
            pool=_parse_pool(extra.get("pool")),
            transfer=_parse_transfer(extra.get("transfer")),
            prefix=_parse_prefix(extra.get("prefix")),
        )

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> KVTransferConfig:
        env = os.environ if environ is None else environ
        inline = env.get(ENV_CONFIG)
        path = env.get(ENV_CONFIG_PATH)
        if inline is not None and path is not None:
            raise ValueError(
                f"set only one of {ENV_CONFIG} and {ENV_CONFIG_PATH}, not both"
            )
        if inline is not None:
            if not inline.strip():
                raise ValueError(f"{ENV_CONFIG} must not be empty")
            return cls.from_dict(_loads(inline, ENV_CONFIG))
        if path is not None:
            if not path.strip():
                raise ValueError(f"{ENV_CONFIG_PATH} must not be empty")
            try:
                text = Path(path).read_text(encoding="utf-8")
            except OSError as exc:
                raise ValueError(
                    f"cannot read {ENV_CONFIG_PATH} file {path!r}: {exc}"
                ) from exc
            return cls.from_dict(_loads(text, path))
        raise ValueError(f"neither {ENV_CONFIG} nor {ENV_CONFIG_PATH} is set")


def _loads(text: str, source: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {source}: {exc}") from exc
    if not isinstance(data, dict):
        raise TypeError(f"{source} must contain a JSON object")
    return data


def _parse_pool(raw: Any) -> PoolConfig:
    # Omitting the pool object means pooling stays disabled; when present the
    # pool defaults to enabled and only the store connector may use it.
    if raw is None:
        return PoolConfig(enabled=False)
    raw = _as_mapping(raw, "kv_connector_extra_config.pool")
    _reject_unknown(raw, _POOL_FIELDS, "kv_connector_extra_config.pool")
    return PoolConfig(**dict(raw))


def _parse_transfer(raw: Any) -> TransferConfig:
    if raw is None:
        return TransferConfig()
    raw = _as_mapping(raw, "kv_connector_extra_config.transfer")
    _reject_unknown(raw, _TRANSFER_FIELDS, "kv_connector_extra_config.transfer")
    return TransferConfig(**dict(raw))


def _parse_prefix(raw: Any) -> PrefixConfig:
    if raw is None:
        return PrefixConfig()
    raw = _as_mapping(raw, "kv_connector_extra_config.prefix")
    _reject_unknown(raw, _PREFIX_FIELDS, "kv_connector_extra_config.prefix")
    return PrefixConfig(**dict(raw))
