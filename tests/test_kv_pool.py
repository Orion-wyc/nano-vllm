from __future__ import annotations

import unittest
from types import SimpleNamespace

from nanovllm.serving.kv_pool import (
    OBJECT_ALREADY_EXISTS,
    GetItem,
    MooncakePoolClient,
    PutItem,
)


class FakeStore:
    """Configurable Store double that records batch call shapes."""

    def __init__(self):
        self.exist_handler = lambda keys: [1] * len(keys)
        self.put_handler = lambda keys: [0] * len(keys)
        self.get_handler = lambda keys: [1] * len(keys)
        self.register_handler = lambda ptr, nbytes: 0

        self.exist_calls: list[list[str]] = []
        self.put_calls: list[tuple[list[str], list[list[int]], list[list[int]]]] = []
        self.get_calls: list[tuple[list[str], list[list[int]], list[list[int]]]] = []
        self.registered: list[tuple[int, int]] = []
        self.closed = False

    def batch_is_exist(self, keys):
        keys = list(keys)
        self.exist_calls.append(keys)
        return self.exist_handler(keys)

    def batch_put_from_multi_buffers(self, keys, all_ptrs, all_sizes):
        keys = list(keys)
        self.put_calls.append((keys, [list(p) for p in all_ptrs], [list(s) for s in all_sizes]))
        return self.put_handler(keys)

    def batch_get_into_multi_buffers(self, keys, all_ptrs, all_sizes):
        keys = list(keys)
        self.get_calls.append((keys, [list(p) for p in all_ptrs], [list(s) for s in all_sizes]))
        return self.get_handler(keys)

    def register_buffer(self, ptr, nbytes):
        self.registered.append((ptr, nbytes))
        return self.register_handler(ptr, nbytes)

    def close(self):
        self.closed = True


def make_client(store, max_batch_keys=2):
    client = MooncakePoolClient(
        SimpleNamespace(max_batch_keys=max_batch_keys), store=store
    )
    client.setup()
    return client


def put(key, *segments):
    return PutItem(key, tuple(segments))


def get(key, *segments):
    return GetItem(key, tuple(segments))


class ItemTests(unittest.TestCase):
    def test_items_normalize_and_report_total_bytes(self):
        item = PutItem("k", [(0x1000, 8), (0x2000, 16)])
        self.assertEqual(item.segments, ((0x1000, 8), (0x2000, 16)))
        self.assertEqual(item.total_bytes, 24)

        fetched = GetItem("k", ((0x3000, 4),))
        self.assertEqual(fetched.total_bytes, 4)

    def test_items_reject_invalid_segments(self):
        with self.assertRaises(ValueError):
            PutItem("", ((0, 8),))
        with self.assertRaises(ValueError):
            PutItem("k", ())
        with self.assertRaises(ValueError):
            PutItem("k", ((-1, 8),))
        with self.assertRaises(ValueError):
            PutItem("k", ((0, 0),))
        with self.assertRaises(TypeError):
            PutItem("k", "not-segments")


class ExistsTests(unittest.TestCase):
    def test_chunks_by_max_batch_keys_and_maps_flags(self):
        store = FakeStore()
        flags = {"a": 1, "b": 0, "c": 1, "d": -2, "e": 1}
        store.exist_handler = lambda keys: [flags[key] for key in keys]
        client = make_client(store, max_batch_keys=2)

        result = client.exists(["a", "b", "c", "d", "e"])

        self.assertEqual(result, [True, False, True, False, True])
        self.assertEqual([len(call) for call in store.exist_calls], [2, 2, 1])
        self.assertEqual(store.exist_calls[0], ["a", "b"])
        self.assertEqual(store.exist_calls[2], ["e"])

    def test_exception_only_fails_that_chunk(self):
        store = FakeStore()

        def handler(keys):
            if "c" in keys:
                raise RuntimeError("store unavailable")
            return [1] * len(keys)

        store.exist_handler = handler
        client = make_client(store, max_batch_keys=2)

        self.assertEqual(
            client.exists(["a", "b", "c", "d", "e"]),
            [True, True, False, False, True],
        )

    def test_empty_and_short_status_lists(self):
        store = FakeStore()
        store.exist_handler = lambda keys: [1]
        client = make_client(store, max_batch_keys=2)
        self.assertEqual(client.exists([]), [])
        self.assertEqual(client.exists(["a", "b", "c"]), [True, False, True])


class PutTests(unittest.TestCase):
    def test_chunking_statuses_and_multi_buffer_shape(self):
        store = FakeStore()
        statuses = {
            "a": 0,
            "b": OBJECT_ALREADY_EXISTS,
            "c": -1,
            "d": 0,
            "e": -2,
        }
        store.put_handler = lambda keys: [statuses[key] for key in keys]
        client = make_client(store, max_batch_keys=2)

        items = [
            put("a", (0x1000, 8), (0x2000, 8)),
            put("b", (0x3000, 8)),
            put("c", (0x4000, 8)),
            put("d", (0x5000, 8)),
            put("e", (0x6000, 8)),
        ]
        result = client.put(items)

        self.assertEqual(result, [True, True, False, True, False])
        self.assertEqual([len(call[0]) for call in store.put_calls], [2, 2, 1])
        first_keys, first_ptrs, first_sizes = store.put_calls[0]
        self.assertEqual(first_keys, ["a", "b"])
        self.assertEqual(first_ptrs, [[0x1000, 0x2000], [0x3000]])
        self.assertEqual(first_sizes, [[8, 8], [8]])

    def test_exception_only_fails_that_chunk(self):
        store = FakeStore()

        def handler(keys):
            if "c" in keys:
                raise RuntimeError("put boom")
            return [0] * len(keys)

        store.put_handler = handler
        client = make_client(store, max_batch_keys=2)

        result = client.put(
            [put("a", (0x1000, 8)), put("b", (0x2000, 8)), put("c", (0x3000, 8))]
        )
        self.assertEqual(result, [True, True, False])

    def test_short_status_list_marks_remaining_false(self):
        store = FakeStore()
        store.put_handler = lambda keys: [0]
        client = make_client(store, max_batch_keys=2)
        self.assertEqual(
            client.put([put("a", (0x1000, 8)), put("b", (0x2000, 8))]),
            [True, False],
        )

    def test_empty_put_list(self):
        store = FakeStore()
        client = make_client(store)
        self.assertEqual(client.put([]), [])
        self.assertEqual(store.put_calls, [])


class GetTests(unittest.TestCase):
    def test_success_short_read_and_negative_are_distinguished(self):
        store = FakeStore()
        # Each object is 15 bytes: 10 + 5.
        statuses = {"a": 15, "b": 14, "c": -4, "d": 15, "e": 0}
        store.get_handler = lambda keys: [statuses[key] for key in keys]
        client = make_client(store, max_batch_keys=2)

        items = [
            get("a", (0x1000, 10), (0x2000, 5)),
            get("b", (0x3000, 10), (0x4000, 5)),
            get("c", (0x5000, 15)),
            get("d", (0x6000, 15)),
            get("e", (0x7000, 15)),
        ]
        result = client.get(items)

        self.assertEqual(result, [True, False, False, True, False])
        self.assertEqual([len(call[0]) for call in store.get_calls], [2, 2, 1])
        first_keys, first_ptrs, first_sizes = store.get_calls[0]
        self.assertEqual(first_keys, ["a", "b"])
        self.assertEqual(first_ptrs, [[0x1000, 0x2000], [0x3000, 0x4000]])
        self.assertEqual(first_sizes, [[10, 5], [10, 5]])

    def test_exception_only_fails_that_chunk(self):
        store = FakeStore()

        def handler(keys):
            if "c" in keys:
                raise RuntimeError("get boom")
            return [sum(1 for _ in key) for key in keys]

        store.get_handler = handler
        client = make_client(store, max_batch_keys=2)
        result = client.get(
            [get("a", (0x1000, 1)), get("b", (0x2000, 1)), get("c", (0x3000, 1))]
        )
        self.assertEqual(result, [True, True, False])

    def test_empty_get_list(self):
        store = FakeStore()
        client = make_client(store)
        self.assertEqual(client.get([]), [])
        self.assertEqual(store.get_calls, [])


class LifecycleTests(unittest.TestCase):
    def test_register_buffers_deduplicates(self):
        store = FakeStore()
        client = make_client(store)

        client.register_buffers([(0x1000, 8), (0x1000, 8), (0x2000, 16)])

        self.assertEqual(store.registered, [(0x1000, 8), (0x2000, 16)])

    def test_register_buffer_failure_raises(self):
        store = FakeStore()
        store.register_handler = lambda ptr, nbytes: -1
        client = make_client(store)

        with self.assertRaises(RuntimeError):
            client.register_buffers([(0x1000, 8)])

    def test_close_is_idempotent_and_disables_data_plane(self):
        store = FakeStore()
        client = make_client(store)

        client.close()
        client.close()

        self.assertTrue(store.closed)
        with self.assertRaises(RuntimeError):
            client.exists(["a"])

    def test_injected_store_setup_is_a_noop(self):
        store = FakeStore()
        client = MooncakePoolClient(SimpleNamespace(max_batch_keys=8), store=store)
        client.setup()
        client.setup()
        self.assertEqual(store.exist_calls, [])
        self.assertEqual(client.max_batch_keys, 8)


if __name__ == "__main__":
    unittest.main()
