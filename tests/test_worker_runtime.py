"""WorkerRuntime pool, handoff and pull paths with fake dependencies."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

import torch

from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams
from nanovllm.serving.kv_pool_worker import PutCompletion
from nanovllm.serving.kv_registry import LiveKVRegistry
from nanovllm.serving.kv_transfer_config import (
    CONNECTOR,
    STORE_CONNECTOR,
    KVTransferConfig,
)
from nanovllm.serving.layout import KVLayout
from nanovllm.serving.pd_handoff import NOTIFY_TYPE, build_pull_notify
from nanovllm.serving.te_worker import PrefillTransfer
from nanovllm.serving.worker_runtime import MooncakeConfig, WorkerRuntime

BLOCK_SIZE = 4
NUM_BLOCKS = 8
LAYERS = 2
HEADS = 2
DIM = 3


class FakeModelRunner:
    def __init__(self, kv_cache):
        self.kv_cache = kv_cache
        self.model = None
        self.calls = []

    def call(self, name, *args):
        self.calls.append((name, args))
        if name == "run":
            return [7] * len(args[0])
        if name == "export_state":
            return ["state"]
        return None


class FakePoolClient:
    def __init__(self):
        self.get_result: list[bool] = [True]
        self.put_result: list[bool] = [True]
        self.get_exception: Exception | None = None
        self.put_exception: Exception | None = None
        self.get_calls = []
        self.put_calls = []
        self.registered = []
        self.setup_called = False
        self.closed = False

    def setup(self):
        self.setup_called = True

    def register_buffers(self, segments):
        self.registered.extend(segments)

    def exists(self, keys):
        return [True] * len(keys)

    def get(self, items):
        self.get_calls.append(list(items))
        if self.get_exception is not None:
            raise self.get_exception
        return list(self.get_result)

    def put(self, items):
        self.put_calls.append(list(items))
        if self.put_exception is not None:
            raise self.put_exception
        return list(self.put_result)

    def close(self):
        self.closed = True


class ImmediatePoolWorker:
    """Runs puts inline so tests do not depend on worker threads."""

    def __init__(self, client):
        self.client = client
        self.tasks = []
        self.completions = []
        self.closed = False

    def submit_put_task(self, task):
        self.tasks.append(task)
        try:
            results = self.client.put(task.items)
        except Exception as exc:  # noqa: BLE001 - mirror KVPoolWorker
            self.completions.append(PutCompletion(task, False, str(exc)))
            return True
        success = len(results) == len(task.items) and all(bool(v) for v in results)
        self.completions.append(
            PutCompletion(task, success, None if success else "kv pool put failed")
        )
        return True

    def get_put_finished(self):
        finished = self.completions
        self.completions = []
        return finished

    def close(self):
        self.closed = True


class FakeTE:
    def __init__(self, host="10.0.0.1", port=9000, generation=7):
        self.host = host
        self.rpc_port = port
        self.segment = f"{host}:{port}"
        self.device = ""
        self.generation = generation
        self.registered = []
        self.reads = []
        self.notifies = []
        self.closed = False

    def register(self, ptrs, sizes):
        self.registered.append((list(ptrs), list(sizes)))

    def read_with_notify(self, segment, ranges, notify):
        self.reads.append((segment, list(ranges), notify))
        if isinstance(notify, (tuple, list)) and len(notify) == 2:
            self.notifies.append(SimpleNamespace(msg=notify[1]))
        return sum(item.length for item in ranges)

    def get_notifies(self):
        pending = self.notifies
        self.notifies = []
        return pending

    def close(self):
        self.closed = True


def make_kv_cache(blocks=NUM_BLOCKS):
    return torch.empty(2, LAYERS, blocks, BLOCK_SIZE, HEADS, DIM)


def make_engine(blocks=NUM_BLOCKS, max_num_seqs=4, kv_cache=None):
    engine = object.__new__(LLMEngine)
    engine.config = SimpleNamespace(
        kvcache_block_size=BLOCK_SIZE,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=16,
        max_model_len=128,
        num_kvcache_blocks=blocks,
        enable_prefix_caching=False,
        eos=-1,
    )
    engine.scheduler = Scheduler(engine.config)
    engine.model_runner = FakeModelRunner(
        kv_cache if kv_cache is not None else make_kv_cache(blocks)
    )
    return engine


def make_layout(kv_cache=None, scope="test-scope"):
    cache = kv_cache if kv_cache is not None else make_kv_cache()
    return KVLayout.from_tensors(cache, {}, scope=scope)


class FakeLinearAttention:
    def __init__(self, slots=4):
        self.conv_state = torch.zeros(slots, 5, 2)
        self.recurrent_state = torch.zeros(slots, 2, 3, 2)


class FakeLayer:
    layer_type = "linear_attention"

    def __init__(self):
        self.linear_attn = FakeLinearAttention()


class FakeModel:
    def __init__(self):
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(layers=[FakeLayer()])
        )


def make_config(role="kv_producer", pool=False, state_snapshots=None):
    payload = {"kv_connector": CONNECTOR, "kv_role": role}
    if pool:
        payload["kv_connector"] = STORE_CONNECTOR
        extra = {"pool": {"enabled": True}}
        if state_snapshots is not None:
            extra["prefix"] = {"state_snapshots": state_snapshots}
        payload["kv_connector_extra_config"] = extra
    return KVTransferConfig.from_dict(payload)


def build_handoff(layout, block_ids=(1, 2), state_slot=-1):
    remote_cache = make_kv_cache()
    remote_te = FakeTE(host="10.0.0.9", port=9100, generation=11)
    registry = LiveKVRegistry(layout, remote_te, remote_cache, {}, "engine-prefill")
    transfer = PrefillTransfer(
        remote_te,
        layout,
        registry,
        pin_blocks=lambda ids: None,
        unpin_blocks=lambda ids: None,
    )
    handoff = transfer.handoff(
        transfer_id="xfer-test",
        remote_request_id="req-decode",
        token_ids=list(range(8)) + [8],
        num_prompt_tokens=8,
        first_token=8,
        eos_token_id=99,
        block_ids=block_ids,
        state_slot=state_slot,
    )
    return handoff, registry, remote_te


class RuntimeTestBase(unittest.TestCase):
    def setUp(self):
        self.block_size = Sequence.block_size
        Sequence.block_size = BLOCK_SIZE

    def tearDown(self):
        Sequence.block_size = self.block_size

    def build(
        self,
        *,
        role="kv_producer",
        pool=False,
        clock=None,
        notify_timeout_s=None,
        kv_cache=None,
        layout=None,
        client=None,
        te=None,
        state_snapshots=None,
    ):
        engine = make_engine(kv_cache=kv_cache)
        layout = layout or make_layout(engine.model_runner.kv_cache)
        if pool:
            client = client or FakePoolClient()
            worker = ImmediatePoolWorker(client)
        else:
            client = None
            worker = None
        te = te if te is not None else FakeTE()
        kwargs = {}
        if clock is not None:
            kwargs["clock"] = clock
        if notify_timeout_s is not None:
            kwargs["notify_timeout_s"] = notify_timeout_s
        runtime = WorkerRuntime(
            engine,
            make_config(role=role, pool=pool, state_snapshots=state_snapshots),
            layout=layout,
            pool_client=client,
            pool_worker=worker,
            te=te,
            engine_id="worker-0",
            **kwargs,
        )
        return runtime, engine, client, worker, te


class PoolLoadTests(RuntimeTestBase):
    def test_pool_load_fetches_kv_keys_and_attaches_blocks(self):
        runtime, engine, client, _, _ = self.build(role="kv_consumer", pool=True)
        token_ids = list(range(10))
        hashes = runtime.prefix.block_hashes(token_ids)[:2]
        prefix_match = {
            "num_blocks": 2,
            "num_tokens": 8,
            "block_hashes": hashes,
            "state_key": None,
        }
        client.get_result = [True, True]

        payload = runtime.load_prefix_blocks(token_ids, prefix_match)

        self.assertIsNotNone(payload)
        self.assertEqual(payload["num_blocks"], 2)
        self.assertEqual(payload["num_tokens"], 8)
        block_ids = payload["prefix_block_ids"]
        self.assertEqual(len(block_ids), 2)
        requested = client.get_calls[0]
        self.assertEqual(
            [item.key for item in requested],
            [runtime.prefix.kv_key(value) for value in hashes],
        )
        for item in requested:
            self.assertEqual(len(item.segments), runtime.layout.num_planes)
            self.assertEqual(len(item.segments), 2 * LAYERS)
        used = engine.scheduler.block_manager.used_block_ids
        for block_id in block_ids:
            self.assertIn(block_id, used)

    def test_pool_load_miss_falls_back_and_frees_blocks(self):
        runtime, engine, client, _, _ = self.build(role="kv_consumer", pool=True)
        token_ids = list(range(10))
        hashes = runtime.prefix.block_hashes(token_ids)[:2]
        client.get_result = [True, False]

        payload = runtime.load_prefix_blocks(
            token_ids,
            {"num_blocks": 2, "num_tokens": 8, "block_hashes": hashes},
        )

        self.assertIsNone(payload)
        manager = engine.scheduler.block_manager
        self.assertEqual(manager.used_block_ids, set())
        self.assertEqual(len(manager.free_block_ids), NUM_BLOCKS)

    def test_pool_load_exception_falls_back(self):
        runtime, _, client, _, _ = self.build(role="kv_consumer", pool=True)
        token_ids = list(range(10))
        hashes = runtime.prefix.block_hashes(token_ids)[:2]
        client.get_exception = RuntimeError("store down")

        payload = runtime.load_prefix_blocks(
            token_ids,
            {"num_blocks": 2, "num_tokens": 8, "block_hashes": hashes},
        )

        self.assertIsNone(payload)

    def test_pool_load_without_free_blocks_falls_back(self):
        runtime, engine, _, _, _ = self.build(role="kv_consumer", pool=True)
        manager = engine.scheduler.block_manager
        manager.allocate_blocks(NUM_BLOCKS - 1)
        token_ids = list(range(10))
        hashes = runtime.prefix.block_hashes(token_ids)[:2]

        payload = runtime.load_prefix_blocks(
            token_ids,
            {"num_blocks": 2, "num_tokens": 8, "block_hashes": hashes},
        )

        self.assertIsNone(payload)

    def test_pool_load_clamps_prefix_below_prompt_length(self):
        runtime, _, client, _, _ = self.build(role="kv_consumer", pool=True)
        token_ids = list(range(5))
        hashes = runtime.prefix.block_hashes(token_ids + [0, 0, 0])[:2]
        client.get_result = [True]

        payload = runtime.load_prefix_blocks(
            token_ids, {"num_blocks": 2, "num_tokens": 8, "block_hashes": hashes}
        )

        self.assertEqual(payload["num_blocks"], 1)
        self.assertEqual(len(client.get_calls[0]), 1)

    def test_prefill_uses_loaded_prefix_then_puts(self):
        runtime, engine, client, worker, _ = self.build(
            role="kv_consumer", pool=True
        )
        token_ids = list(range(13))
        hashes = runtime.prefix.block_hashes(token_ids)[:2]
        client.get_result = [True, True]
        client.put_result = [True, True, True]

        result = runtime.prefill(
            token_ids,
            SamplingParams(max_tokens=4),
            prefix_match={"num_blocks": 2, "num_tokens": 8, "block_hashes": hashes},
            request_id="req-1",
        )

        self.assertEqual(result["prefix_blocks"], 2)
        self.assertEqual(result["prefix_tokens"], 8)
        self.assertEqual(len(worker.tasks), 1)
        self.assertEqual(len(worker.tasks[0].items), 3)
        self.assertEqual(worker.tasks[0].seq_id, result["seq_id"])
        self.assertEqual(engine.held_count(), 1)

        runtime.poll_puts()

        self.assertEqual(runtime.coordinator.pending_count, 0)
        self.assertEqual(engine.held_count(), 0)
        self.assertEqual(engine.scheduler.block_manager.used_block_ids, set())


class PoolPutTests(RuntimeTestBase):
    def test_pool_put_covers_complete_blocks_with_multi_segments(self):
        runtime, engine, client, worker, _ = self.build(
            role="kv_consumer", pool=True
        )
        prompt = list(range(9))
        client.put_result = [True, True]

        result = runtime.prefill(prompt, SamplingParams(max_tokens=4))

        self.assertEqual(len(worker.tasks), 1)
        task = worker.tasks[0]
        expected_hashes = runtime.prefix.block_hashes(prompt)[:2]
        self.assertEqual(
            [item.key for item in task.items],
            [runtime.prefix.kv_key(value) for value in expected_hashes],
        )
        for item in task.items:
            self.assertEqual(len(item.segments), runtime.layout.num_planes)
        self.assertEqual(engine.held_count(), 1)
        self.assertTrue(engine.scheduler.block_manager.pin_counts)

        runtime.poll_puts()

        self.assertEqual(engine.held_count(), 0)
        self.assertEqual(engine.scheduler.block_manager.pin_counts, {})
        self.assertEqual(engine.scheduler.block_manager.used_block_ids, set())
        self.assertEqual(result["seq_id"], task.seq_id)

    def test_pool_put_skips_partial_block_and_short_prompt(self):
        runtime, _, _, worker, _ = self.build(role="kv_consumer", pool=True)

        runtime.prefill(list(range(3)), SamplingParams(max_tokens=4))
        self.assertEqual(worker.tasks, [])
        runtime.poll_puts()

    def test_pool_put_failure_still_releases_blocks(self):
        runtime, engine, client, _, _ = self.build(
            role="kv_consumer", pool=True
        )
        client.put_result = [False, False]

        runtime.prefill(list(range(9)), SamplingParams(max_tokens=4))
        completions = runtime.poll_puts()

        self.assertEqual(len(completions), 1)
        self.assertFalse(completions[0].success)
        self.assertEqual(engine.held_count(), 0)
        self.assertEqual(engine.scheduler.block_manager.used_block_ids, set())

    def test_pool_put_exception_does_not_break_generation(self):
        runtime, engine, client, _, _ = self.build(role="kv_consumer", pool=True)
        client.put_exception = RuntimeError("disk gone")

        runtime.prefill(list(range(9)), SamplingParams(max_tokens=4))
        runtime.poll_puts()

        self.assertEqual(engine.held_count(), 0)


class StatePoolTests(RuntimeTestBase):
    def _state_runtime(self):
        engine = make_engine()
        engine.model_runner.model = FakeModel()
        conv = engine.model_runner.model.model.language_model.layers[
            0
        ].linear_attn.conv_state
        recurrent = engine.model_runner.model.model.language_model.layers[
            0
        ].linear_attn.recurrent_state
        layout = KVLayout.from_tensors(
            engine.model_runner.kv_cache,
            {
                "layer0.conv_state": conv,
                "layer0.recurrent_state": recurrent,
            },
            scope="state-scope",
        )
        client = FakePoolClient()
        worker = ImmediatePoolWorker(client)
        runtime = WorkerRuntime(
            engine,
            make_config(role="kv_consumer", pool=True),
            layout=layout,
            pool_client=client,
            pool_worker=worker,
            te=FakeTE(),
            engine_id="worker-state",
        )
        return runtime, engine, client, worker

    def test_pool_load_fetches_state_into_a_slot(self):
        runtime, engine, client, _ = self._state_runtime()
        token_ids = list(range(9))
        hashes = runtime.prefix.block_hashes(token_ids)[:2]
        state_key = runtime.prefix.state_key(hashes[-1])
        client.get_result = [True, True, True]

        payload = runtime.load_prefix_blocks(
            token_ids,
            {
                "num_blocks": 2,
                "num_tokens": 8,
                "block_hashes": hashes,
                "state_key": state_key,
            },
        )

        self.assertIsNotNone(payload)
        self.assertGreaterEqual(payload["state_slot"], 0)
        items = client.get_calls[0]
        self.assertEqual(len(items), 3)
        self.assertEqual(items[-1].key, state_key)
        self.assertEqual(len(items[-1].segments), 2)
        self.assertIn(payload["state_slot"], engine.scheduler.block_manager.used_state_slots)

    def test_block_snapshots_write_every_complete_boundary(self):
        engine = make_engine()
        engine.model_runner.model = FakeModel()
        conv = engine.model_runner.model.model.language_model.layers[
            0
        ].linear_attn.conv_state
        recurrent = engine.model_runner.model.model.language_model.layers[
            0
        ].linear_attn.recurrent_state
        layout = KVLayout.from_tensors(
            engine.model_runner.kv_cache,
            {
                "layer0.conv_state": conv,
                "layer0.recurrent_state": recurrent,
            },
            scope="state-scope",
        )
        client = FakePoolClient()
        client.put_result = [True] * 8
        worker = ImmediatePoolWorker(client)
        runtime = WorkerRuntime(
            engine,
            make_config(
                role="kv_consumer", pool=True, state_snapshots="block"
            ),
            layout=layout,
            pool_client=client,
            pool_worker=worker,
            te=FakeTE(),
            engine_id="worker-state",
        )

        runtime.prefill(list(range(12)), SamplingParams(max_tokens=2))

        self.assertEqual(len(worker.tasks), 1)
        task = worker.tasks[0]
        keys = [item.key for item in task.items]
        self.assertEqual(len(keys), 4)
        self.assertTrue(keys[0].startswith("nano:kv:v1:state-scope:"))
        self.assertTrue(keys[1].startswith("nano:state:v1:state-scope:"))
        self.assertTrue(keys[2].startswith("nano:kv:v1:state-scope:"))
        self.assertTrue(keys[3].startswith("nano:state:v1:state-scope:"))
        self.assertEqual(len(task.items[1].segments), 2)
        self.assertEqual(len(task.items[3].segments), 2)
        self.assertEqual(len(runtime._snapshot_slots[task.task_id]), 2)

        runtime.poll_puts()

        self.assertEqual(runtime._snapshot_slots, {})
        self.assertEqual(engine.scheduler.block_manager.used_state_slots, set())

    def test_pool_put_includes_final_state_item(self):
        runtime, engine, client, worker = self._state_runtime()
        token_ids = list(range(13))
        hashes = runtime.prefix.block_hashes(token_ids)[:2]
        full_hashes = runtime.prefix.block_hashes(token_ids)
        state_key = runtime.prefix.state_key(full_hashes[-1])
        client.get_result = [True, True, True]
        client.put_result = [True, True, True, True]

        runtime.prefill(
            token_ids,
            SamplingParams(max_tokens=4),
            prefix_match={
                "num_blocks": 2,
                "num_tokens": 8,
                "block_hashes": hashes,
                "state_key": state_key,
            },
        )

        self.assertEqual(len(worker.tasks), 1)
        items = worker.tasks[0].items
        self.assertEqual(len(items), 4)
        self.assertEqual(items[-1].key, state_key)
        self.assertEqual(len(items[-1].segments), 2)

        runtime.poll_puts()

        self.assertEqual(engine.held_count(), 0)
        self.assertEqual(engine.scheduler.block_manager.used_state_slots, set())


class TransferPrefillTests(RuntimeTestBase):
    def test_prefill_publishes_handoff_and_pins_blocks(self):
        runtime, engine, _, _, te = self.build(role="kv_producer")
        result = runtime.prefill(
            list(range(9)), SamplingParams(max_tokens=4), request_id="req-p"
        )

        params = result["kv_transfer_params"]
        self.assertTrue(params["do_remote_prefill"])
        self.assertEqual(params["remote_request_id"], "req-p")
        self.assertEqual(params["token_ids"], list(range(9)) + [7])
        self.assertEqual(params["num_prompt_tokens"], 9)
        self.assertEqual(params["remote_block_ids"], result["block_table"])
        self.assertEqual(
            params["agent_metadata"]["fingerprint"], runtime.layout.fingerprint
        )
        self.assertEqual(runtime.prefill_transfer.num_pending, 1)
        self.assertEqual(engine.held_count(), 1)
        self.assertTrue(engine.scheduler.block_manager.pin_counts)
        self.assertEqual(len(te.registered), 1)

    def test_notify_releases_held_blocks(self):
        runtime, engine, _, _, te = self.build(role="kv_producer")
        result = runtime.prefill(list(range(9)), SamplingParams(max_tokens=4))
        handoff = runtime.parse_handoff(result["kv_transfer_params"])
        te.notifies.append(
            SimpleNamespace(msg=build_pull_notify(handoff, nbytes=128))
        )

        released = runtime.poll_notifies()

        self.assertEqual(released, [handoff.transfer_id])
        self.assertEqual(runtime.prefill_transfer.num_pending, 0)
        self.assertEqual(engine.held_count(), 0)
        self.assertEqual(engine.scheduler.block_manager.used_block_ids, set())
        self.assertEqual(engine.scheduler.block_manager.pin_counts, {})

    def test_notify_timeout_releases_held_blocks(self):
        now = [0.0]
        runtime, engine, _, _, _ = self.build(
            role="kv_producer", clock=lambda: now[0], notify_timeout_s=5.0
        )
        runtime.prefill(list(range(9)), SamplingParams(max_tokens=4))

        self.assertEqual(runtime.poll_notifies(), [])
        self.assertEqual(engine.held_count(), 1)

        now[0] = 10.0
        released = runtime.poll_notifies()

        self.assertEqual(len(released), 1)
        self.assertEqual(engine.held_count(), 0)
        self.assertEqual(engine.scheduler.block_manager.used_block_ids, set())

    def test_stale_notify_is_ignored(self):
        runtime, engine, _, _, _ = self.build(role="kv_producer")
        runtime.prefill(list(range(9)), SamplingParams(max_tokens=4))

        self.assertEqual(runtime.poll_notifies(), [])
        self.assertEqual(engine.held_count(), 1)

        runtime.te.notifies.append(
            SimpleNamespace(
                msg=json.dumps(
                    {"type": NOTIFY_TYPE, "request_id": "nope", "status": "ok"}
                )
            )
        )
        self.assertEqual(runtime.poll_notifies(), [])
        self.assertEqual(engine.held_count(), 1)


class DecodePullTests(RuntimeTestBase):
    def _handoff(self, layout, block_ids=(1, 2), state_slot=-1):
        return build_handoff(layout, block_ids=block_ids, state_slot=state_slot)

    def test_fingerprint_mismatch_is_rejected(self):
        layout = make_layout()
        handoff, _, _ = self._handoff(layout)
        other_layout = make_layout(scope="other-scope")
        runtime, engine, _, _, _ = self.build(
            role="kv_consumer", layout=other_layout
        )
        used_before = set(engine.scheduler.block_manager.used_block_ids)

        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            runtime.pull(handoff.to_params(), SamplingParams(max_tokens=4))

        self.assertEqual(engine.scheduler.block_manager.used_block_ids, used_before)
        self.assertEqual(engine.held_count(), 0)

    def test_pull_merges_contiguous_ranges_and_imports_sequence(self):
        layout = make_layout()
        handoff, registry, _ = self._handoff(layout, block_ids=(1, 2))
        runtime, engine, _, _, te = self.build(role="kv_consumer", layout=layout)

        seq_id, completion = runtime.pull(
            handoff.to_params(), SamplingParams(max_tokens=4), request_id="req-d"
        )

        self.assertEqual(completion, [8])
        self.assertEqual(len(te.reads), 1)
        segment, ranges, notify = te.reads[0]
        self.assertEqual(segment, handoff.agent_metadata.segment)
        self.assertEqual(len(ranges), layout.num_planes)
        plane_bytes = layout.plane_bytes
        seq = next(s for s in engine.scheduler.waiting if s.seq_id == seq_id)
        self.assertEqual(len(seq.block_table), 3)
        local_bases = runtime.registry.plane_bases
        for plane, item in enumerate(ranges):
            self.assertEqual(item.length, 2 * plane_bytes)
            self.assertEqual(item.kind, "block")
            self.assertEqual(
                item.src, registry.plane_bases[plane] + plane_bytes
            )
            self.assertEqual(
                item.dst, local_bases[plane] + seq.block_table[0] * plane_bytes
            )
        self.assertIn(NOTIFY_TYPE, notify[1])
        self.assertEqual(te.notifies[0].msg, notify[1])

    def test_pull_failure_releases_allocated_blocks(self):
        layout = make_layout()
        handoff, _, _ = self._handoff(layout, block_ids=(1, 2))
        runtime, engine, _, _, te = self.build(role="kv_consumer", layout=layout)
        te.read_with_notify = lambda *args: (_ for _ in ()).throw(
            RuntimeError("te down")
        )

        with self.assertRaises(RuntimeError):
            runtime.pull(handoff.to_params(), SamplingParams(max_tokens=4))

        self.assertEqual(engine.scheduler.block_manager.used_block_ids, set())
        self.assertEqual(engine.scheduler.block_manager.used_state_slots, set())

    def test_parse_handoff_accepts_json(self):
        layout = make_layout()
        handoff, _, _ = self._handoff(layout)
        runtime, _, _, _, _ = self.build(role="kv_consumer", layout=layout)

        parsed = runtime.parse_handoff(handoff.to_json())

        self.assertEqual(parsed.transfer_id, handoff.transfer_id)
        with self.assertRaises(TypeError):
            runtime.parse_handoff(123)


class InternalApiIntegrationTests(RuntimeTestBase):
    def _app(self, runtime, role):
        from fastapi.testclient import TestClient

        from nanovllm.serving.internal_api import create_internal_app

        app = create_internal_app(
            runtime,
            model="fake-model",
            role=role,
            layout=runtime.layout,
            kv_config=runtime.kv_config,
            worker_id="worker-0",
        )
        return TestClient(app)

    def test_prefill_endpoint_returns_handoff(self):
        runtime, _, _, _, _ = self.build(role="kv_producer")
        client = self._app(runtime, "prefill")

        response = client.post(
            "/internal/generate",
            json={
                "request_id": "req-p",
                "token_ids": list(range(9)),
                "sampling": {"max_tokens": 1},
                "stream": False,
            },
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["finished"])
        self.assertEqual(body["token_ids"], [7])
        params = body["kv_transfer_params"]
        self.assertTrue(params["do_remote_prefill"])
        self.assertEqual(params["remote_request_id"], "req-p")
        self.assertEqual(params["num_prompt_tokens"], 9)
        self.assertEqual(runtime.prefill_transfer.num_pending, 1)

    def test_prefill_endpoint_with_prefix_match_returns_handoff(self):
        runtime, _, _, _, _ = self.build(role="kv_producer")
        client = self._app(runtime, "prefill")

        response = client.post(
            "/internal/generate",
            json={
                "request_id": "req-pp",
                "token_ids": list(range(9)),
                "sampling": {"max_tokens": 1},
                "prefix_match": {"num_blocks": 0, "num_tokens": 0},
                "stream": False,
            },
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        params = body["kv_transfer_params"]
        self.assertEqual(params["remote_request_id"], "req-pp")
        self.assertEqual(params["num_prompt_tokens"], 9)

    def test_decode_endpoint_pulls_and_streams(self):
        layout = make_layout()
        handoff, _, _ = build_handoff(layout, block_ids=(1, 2))
        runtime, engine, _, _, te = self.build(role="kv_consumer", layout=layout)
        client = self._app(runtime, "decode")

        response = client.post(
            "/internal/generate",
            json={
                "request_id": "req-d",
                "token_ids": list(range(8)),
                "sampling": {"max_tokens": 4},
                "kv_transfer_params": handoff.to_params(),
                "stream": False,
            },
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["finished"])
        self.assertEqual(body["token_ids"], [8, 7, 7, 7])
        self.assertEqual(len(te.reads), 1)
        self.assertEqual(te.reads[0][2][0], handoff.transfer_id)
        self.assertEqual(engine.scheduler.block_manager.used_block_ids, set())


class MooncakeConfigTests(unittest.TestCase):
    def test_parses_sizes_and_pool_mapping(self):
        config = MooncakeConfig.from_dict(
            {
                "local_hostname": "10.0.0.2",
                "global_segment_size": "64MB",
                "local_buffer_size": 1024,
                "master_server_address": "10.0.0.3:50051",
                "tenant_id": "t1",
            }
        )

        self.assertEqual(config.global_segment_size, 64 * 1024**2)
        self.assertEqual(config.local_buffer_size, 1024)
        mapping = config.pool_config(make_config(pool=True))
        self.assertEqual(mapping["master"], "10.0.0.3:50051")
        self.assertEqual(mapping["metadata"], "P2PHANDSHAKE")
        self.assertEqual(mapping["tenant"], "t1")

    def test_env_is_required(self):
        with self.assertRaisesRegex(ValueError, "MOONCAKE_CONFIG_PATH"):
            MooncakeConfig.from_env({})


if __name__ == "__main__":
    unittest.main()
