import os
import subprocess
import sys
import textwrap
import unittest
from unittest import mock

from nanovllm.serving import transfer_engine as te_module
from nanovllm.serving.transfer_engine import (
    MooncakeTE,
    PullRange,
    get_transfer_engine,
    reset_transfer_engine,
)


class FakeInnerEngine:
    """Stand-in for ``mooncake.engine.TransferEngine``."""

    def __init__(self):
        self.registered = []
        self.unregistered = []
        self.batches = []
        self.closed = False

    def get_rpc_port(self):
        return 4567

    def register_memory(self, ptr, size):
        self.registered.append((ptr, size))
        return 0

    def unregister_memory(self, ptr):
        self.unregistered.append(ptr)
        return 0

    def batch_transfer_sync(self, segment, dst, src, length, opcode, notify):
        self.batches.append((segment, dst, src, length, opcode, notify))
        return 5

    def get_notifies(self):
        return ["notify-1"]

    def close(self):
        self.closed = True


class ImportSafetyTests(unittest.TestCase):
    def test_import_and_use_without_mooncake(self):
        script = textwrap.dedent(
            """
            import sys

            class Blocker:
                def find_spec(self, name, path=None, target=None):
                    if name == "mooncake" or name.startswith("mooncake."):
                        raise ImportError("mooncake blocked by test")
                    return None

            sys.meta_path.insert(0, Blocker())

            from nanovllm.serving import transfer_engine

            assert "mooncake.engine" not in sys.modules
            try:
                transfer_engine.get_transfer_engine("127.0.0.1")
            except RuntimeError as exc:
                assert "Mooncake TransferEngine" in str(exc), str(exc)
            else:
                raise AssertionError("expected RuntimeError")
            print("ok")
            """
        )
        env = dict(os.environ)
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            check=False,
            text=True,
            env=env,
            timeout=180,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ok", result.stdout)


class SingletonTests(unittest.TestCase):
    def test_get_transfer_engine_is_lazy_singleton(self):
        created = []

        class StubTE:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.initialized = 0
                created.append(self)

            def initialize(self):
                self.initialized += 1
                return self

        reset_transfer_engine()
        try:
            with mock.patch.object(te_module, "MooncakeTE", StubTE):
                first = get_transfer_engine("10.0.0.1", device="npu0")
                second = get_transfer_engine("10.0.0.2")
        finally:
            reset_transfer_engine()

        self.assertIs(first, second)
        self.assertEqual(len(created), 1)
        self.assertEqual(first.initialized, 1)
        self.assertEqual(first.kwargs["host"], "10.0.0.1")
        self.assertEqual(first.kwargs["device"], "npu0")


class MooncakeTEWrapperTests(unittest.TestCase):
    def make_te(self):
        inner = FakeInnerEngine()
        te = MooncakeTE(
            "127.0.0.1",
            engine=inner,
            notify_factory=lambda name, msg: (name, msg),
            read_opcode="READ",
        )
        te.initialize()
        return te, inner

    def test_initialize_publishes_segment(self):
        te, _ = self.make_te()
        self.assertEqual(te.rpc_port, 4567)
        self.assertEqual(te.segment, "127.0.0.1:4567")
        self.assertGreater(te.generation, 0)

    def test_register_deduplicates_ptr_and_size(self):
        te, inner = self.make_te()
        te.register([100, 100, 200], [4096, 4096, 8192])
        te.register([100, 300], [4096, 16])
        self.assertEqual(
            inner.registered,
            [(100, 4096), (200, 8192), (300, 16)],
        )
        self.assertEqual(te.registered, ((100, 4096), (200, 8192), (300, 16)))
        # Same pointer with a larger size is a different registration.
        te.register([100], [8192])
        self.assertEqual(len(inner.registered), 4)

    def test_register_rejects_mismatched_lengths(self):
        te, _ = self.make_te()
        with self.assertRaises(ValueError):
            te.register([1, 2], [16])

    def test_read_with_notify_builds_batch(self):
        te, inner = self.make_te()
        ranges = [
            PullRange(src=10, dst=20, length=30, kind="kv"),
            PullRange(src=40, dst=50, length=60, kind="state"),
        ]
        ret = te.read_with_notify("10.0.0.9:1234", ranges, ("xfer-1", "done"))
        self.assertEqual(ret, 5)
        segment, dst, src, length, opcode, notify = inner.batches[0]
        self.assertEqual(segment, "10.0.0.9:1234")
        self.assertEqual(dst, [20, 50])
        self.assertEqual(src, [10, 40])
        self.assertEqual(length, [30, 60])
        self.assertEqual(opcode, "READ")
        self.assertEqual(notify, ("xfer-1", "done"))

    def test_empty_ranges_skip_engine(self):
        te, inner = self.make_te()
        self.assertEqual(te.read_with_notify("seg", [], None), 0)
        self.assertEqual(inner.batches, [])

    def test_get_notifies_and_close(self):
        te, inner = self.make_te()
        te.register([100], [64])
        self.assertEqual(te.get_notifies(), ["notify-1"])
        te.close()
        self.assertEqual(inner.unregistered, [100])
        self.assertTrue(inner.closed)
        self.assertEqual(te.registered, ())
        with self.assertRaises(RuntimeError):
            te.get_notifies()


class PullRangeTests(unittest.TestCase):
    def test_rejects_negative_addresses(self):
        with self.assertRaises(ValueError):
            PullRange(src=-1, dst=0, length=1)

    def test_rejects_zero_length(self):
        with self.assertRaises(ValueError):
            PullRange(src=0, dst=0, length=0)


if __name__ == "__main__":
    unittest.main()
