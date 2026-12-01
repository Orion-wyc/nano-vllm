import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanovllm.serving.kv_transfer_config import (
    CONNECTOR,
    ENV_CONFIG,
    ENV_CONFIG_PATH,
    STORE_CONNECTOR,
    KVTransferConfig,
    PoolConfig,
    PrefixConfig,
    TransferConfig,
)

FULL_CONFIG = {
    "kv_connector": STORE_CONNECTOR,
    "kv_role": "kv_producer",
    "kv_connector_extra_config": {
        "pool": {
            "enabled": True,
            "ttl_s": 120,
            "replica_num": 2,
            "max_batch_keys": 64,
            "register_alignment": 1048576,
        },
        "transfer": {
            "notify_timeout_s": 30,
            "pull_workers": 4,
            "queue_size": 128,
        },
        "prefix": {
            "lookahead_tokens": 16,
            "state_snapshots": "block",
        },
    },
}


def env_with(**values):
    return patch.dict(os.environ, values, clear=True)


class KVTransferConfigTests(unittest.TestCase):
    def test_inline_json(self):
        with env_with(**{ENV_CONFIG: json.dumps(FULL_CONFIG)}):
            config = KVTransferConfig.from_env()

        self.assertEqual(config.kv_connector, STORE_CONNECTOR)
        self.assertEqual(config.kv_role, "kv_producer")
        self.assertEqual(
            config.pool,
            PoolConfig(
                enabled=True,
                ttl_s=120.0,
                replica_num=2,
                max_batch_keys=64,
                register_alignment=1048576,
            ),
        )
        self.assertEqual(
            config.transfer,
            TransferConfig(notify_timeout_s=30.0, pull_workers=4, queue_size=128),
        )
        self.assertEqual(
            config.prefix,
            PrefixConfig(lookahead_tokens=16, state_snapshots="block"),
        )

    def test_file_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "kv_transfer_config.json"
            path.write_text(json.dumps(FULL_CONFIG), encoding="utf-8")
            with env_with(**{ENV_CONFIG_PATH: str(path)}):
                config = KVTransferConfig.from_env()

        self.assertEqual(config.kv_connector, STORE_CONNECTOR)
        self.assertEqual(config.pool.ttl_s, 120.0)
        self.assertEqual(config.prefix.state_snapshots, "block")

    def test_environ_argument(self):
        config = KVTransferConfig.from_env(
            environ={ENV_CONFIG: json.dumps(FULL_CONFIG)}
        )
        self.assertEqual(config.kv_connector, STORE_CONNECTOR)

    def test_both_sources_rejected(self):
        with env_with(
            **{ENV_CONFIG: json.dumps(FULL_CONFIG), ENV_CONFIG_PATH: "/tmp/x.json"}
        ), self.assertRaisesRegex(ValueError, "only one"):
            KVTransferConfig.from_env()

    def test_no_source_rejected(self):
        with env_with(), self.assertRaisesRegex(ValueError, "neither"):
            KVTransferConfig.from_env()

    def test_missing_file_rejected(self):
        with env_with(
            **{ENV_CONFIG_PATH: "/tmp/does-not-exist-nano.json"}
        ), self.assertRaisesRegex(ValueError, "cannot read"):
            KVTransferConfig.from_env()

    def test_empty_and_invalid_inline(self):
        with env_with(
            **{ENV_CONFIG: "   "}
        ), self.assertRaisesRegex(ValueError, "must not be empty"):
            KVTransferConfig.from_env()
        with env_with(
            **{ENV_CONFIG: "{not json"}
        ), self.assertRaisesRegex(ValueError, "invalid JSON"):
            KVTransferConfig.from_env()
        with env_with(
            **{ENV_CONFIG: "[]"}
        ), self.assertRaisesRegex(TypeError, "JSON object"):
            KVTransferConfig.from_env()

    def test_defaults(self):
        with env_with(**{ENV_CONFIG: "{}"}):
            config = KVTransferConfig.from_env()

        self.assertEqual(config.kv_connector, CONNECTOR)
        self.assertEqual(config.kv_role, "kv_producer")
        self.assertFalse(config.pool.enabled)
        self.assertEqual(config.pool.ttl_s, 3600.0)
        self.assertEqual(config.pool.replica_num, 1)
        self.assertEqual(config.pool.max_batch_keys, 256)
        self.assertEqual(config.pool.register_alignment, 2097152)
        self.assertEqual(config.transfer.notify_timeout_s, 60.0)
        self.assertEqual(config.transfer.pull_workers, 8)
        self.assertEqual(config.transfer.queue_size, 256)
        self.assertEqual(config.prefix.lookahead_tokens, 0)
        self.assertEqual(config.prefix.state_snapshots, "final")

    def test_store_connector_without_pool_stays_disabled(self):
        config = KVTransferConfig.from_dict({"kv_connector": STORE_CONNECTOR})
        self.assertFalse(config.pool.enabled)

    def test_store_connector_with_empty_pool_enables_pooling(self):
        config = KVTransferConfig.from_dict(
            {
                "kv_connector": STORE_CONNECTOR,
                "kv_connector_extra_config": {"pool": {}},
            }
        )
        self.assertTrue(config.pool.enabled)
        self.assertEqual(config.pool.ttl_s, 3600.0)

    def test_pool_requires_store_connector(self):
        with self.assertRaisesRegex(ValueError, "pool.enabled requires"):
            KVTransferConfig.from_dict(
                {
                    "kv_connector": CONNECTOR,
                    "kv_connector_extra_config": {"pool": {"enabled": True}},
                }
            )
        with self.assertRaisesRegex(ValueError, "pool.enabled requires"):
            KVTransferConfig.from_dict(
                {
                    "kv_connector": CONNECTOR,
                    "kv_connector_extra_config": {"pool": {}},
                }
            )

    def test_partial_nested_objects_use_defaults(self):
        config = KVTransferConfig.from_dict(
            {
                "kv_connector": STORE_CONNECTOR,
                "kv_connector_extra_config": {
                    "pool": {"ttl_s": 10},
                    "transfer": {"pull_workers": 2},
                    "prefix": {"lookahead_tokens": 8},
                },
            }
        )
        self.assertTrue(config.pool.enabled)
        self.assertEqual(config.pool.ttl_s, 10.0)
        self.assertEqual(config.pool.max_batch_keys, 256)
        self.assertEqual(config.transfer.pull_workers, 2)
        self.assertEqual(config.transfer.queue_size, 256)
        self.assertEqual(config.prefix.lookahead_tokens, 8)
        self.assertEqual(config.prefix.state_snapshots, "final")

    def test_unknown_fields(self):
        cases = [
            ({"kv_transfer_config": {}}, "kv_transfer_config"),
            (
                {
                    "kv_connector": STORE_CONNECTOR,
                    "kv_connector_extra_config": {"pool": {"ttl": 10}},
                },
                "ttl",
            ),
            (
                {
                    "kv_connector": STORE_CONNECTOR,
                    "kv_connector_extra_config": {"transfer": {"timeout": 10}},
                },
                "timeout",
            ),
            (
                {
                    "kv_connector": STORE_CONNECTOR,
                    "kv_connector_extra_config": {"prefix": {"snapshots": "final"}},
                },
                "snapshots",
            ),
        ]
        for payload, field in cases:
            with self.subTest(field=field), env_with(
                **{ENV_CONFIG: json.dumps(payload)}
            ), self.assertRaisesRegex(ValueError, field):
                KVTransferConfig.from_env()

    def test_invalid_connector_and_role(self):
        with env_with(
            **{
                ENV_CONFIG: json.dumps(
                    {"kv_connector": "MooncakeConnector", "kv_role": "kv_producer"}
                )
            }
        ), self.assertRaisesRegex(ValueError, "kv_connector"):
            KVTransferConfig.from_env()
        with env_with(
            **{
                ENV_CONFIG: json.dumps(
                    {"kv_connector": CONNECTOR, "kv_role": "producer"}
                )
            }
        ), self.assertRaisesRegex(ValueError, "kv_role"):
            KVTransferConfig.from_env()

    def test_invalid_state_snapshots(self):
        with self.assertRaisesRegex(ValueError, "state_snapshots"):
            KVTransferConfig.from_dict(
                {
                    "kv_connector": STORE_CONNECTOR,
                    "kv_connector_extra_config": {
                        "prefix": {"state_snapshots": "every"}
                    },
                }
            )

    def test_positive_values(self):
        invalid_pools = [
            {"ttl_s": 0},
            {"replica_num": 0},
            {"max_batch_keys": 0},
            {"register_alignment": 0},
        ]
        for pool in invalid_pools:
            with self.subTest(
                pool=pool
            ), self.assertRaisesRegex(ValueError, "pool"):
                KVTransferConfig.from_dict(
                    {
                        "kv_connector": STORE_CONNECTOR,
                        "kv_connector_extra_config": {"pool": pool},
                    }
                )

        invalid_transfers = [
            {"notify_timeout_s": 0},
            {"pull_workers": 0},
            {"queue_size": 0},
        ]
        for transfer in invalid_transfers:
            with self.subTest(
                transfer=transfer
            ), self.assertRaisesRegex(ValueError, "transfer"):
                KVTransferConfig.from_dict(
                    {
                        "kv_connector": STORE_CONNECTOR,
                        "kv_connector_extra_config": {"transfer": transfer},
                    }
                )

        with self.assertRaisesRegex(ValueError, "lookahead_tokens"):
            KVTransferConfig.from_dict(
                {
                    "kv_connector": STORE_CONNECTOR,
                    "kv_connector_extra_config": {
                        "prefix": {"lookahead_tokens": -1}
                    },
                }
            )

    def test_field_types(self):
        with self.assertRaisesRegex(TypeError, "pool.enabled"):
            PoolConfig(enabled=1)
        with self.assertRaisesRegex(TypeError, "pool.ttl_s"):
            PoolConfig(ttl_s="3600")
        with self.assertRaisesRegex(TypeError, "transfer.queue_size"):
            TransferConfig(queue_size=2.0)
        with self.assertRaisesRegex(TypeError, "lookahead_tokens"):
            PrefixConfig(lookahead_tokens=True)
        with self.assertRaisesRegex(TypeError, "kv_connector_extra_config"):
            KVTransferConfig.from_dict(
                {
                    "kv_connector": STORE_CONNECTOR,
                    "kv_connector_extra_config": [],
                }
            )


if __name__ == "__main__":
    unittest.main()
