"""Engine primitives for pooling and P/D: blocks, detach, held prefill."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


class FakeModelRunner:
    """Provider of every ``model_runner.call`` the engine needs, no model."""

    def __init__(self):
        self.calls = []

    def call(self, name, *args):
        self.calls.append((name, args))
        if name == "run":
            return [7] * len(args[0])
        return None

    def names(self):
        return [name for name, _ in self.calls]


def make_config(**overrides):
    values = {
        "kvcache_block_size": 4,
        "max_num_seqs": 2,
        "max_num_batched_tokens": 8,
        "max_model_len": 64,
        "num_kvcache_blocks": 8,
        "enable_prefix_caching": False,
        "eos": -1,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def make_engine(**overrides):
    engine = object.__new__(LLMEngine)
    engine.config = make_config(**overrides)
    engine.scheduler = Scheduler(engine.config)
    engine.model_runner = FakeModelRunner()
    return engine


class BlockManagerPrimitiveTests(unittest.TestCase):
    def setUp(self):
        self.block_size = Sequence.block_size
        Sequence.block_size = 4

    def tearDown(self):
        Sequence.block_size = self.block_size

    def test_allocate_blocks_reserves_ids(self):
        manager = BlockManager(num_blocks=4, block_size=4, max_num_seqs=2)

        block_ids = manager.allocate_blocks(2)

        self.assertEqual(len(block_ids), 2)
        self.assertEqual(set(block_ids), manager.used_block_ids)
        self.assertEqual(len(manager.free_block_ids), 2)
        for block_id in block_ids:
            self.assertEqual(manager.blocks[block_id].ref_count, 1)

    def test_allocate_blocks_rejects_overflow(self):
        manager = BlockManager(num_blocks=2, block_size=4, max_num_seqs=2)
        with self.assertRaises(ValueError):
            manager.allocate_blocks(3)
        with self.assertRaises(ValueError):
            manager.allocate_blocks(-1)

    def test_attach_blocks_marks_used_and_allocates_state(self):
        manager = BlockManager(num_blocks=4, block_size=4, max_num_seqs=2)
        seq = Sequence(list(range(8)), SamplingParams())
        block_ids = manager.allocate_blocks(2)

        manager.attach_blocks(seq, block_ids)

        self.assertEqual(seq.block_table, block_ids)
        self.assertEqual(seq.state_slot, 0)
        self.assertEqual(manager.used_state_slots, {0})
        self.assertEqual(manager.used_block_ids, set(block_ids))
        for block_id in block_ids:
            self.assertEqual(manager.blocks[block_id].ref_count, 1)

    def test_attach_blocks_uses_given_state_slot(self):
        manager = BlockManager(num_blocks=4, block_size=4, max_num_seqs=2)
        seq = Sequence([1, 2, 3, 4], SamplingParams())
        block_ids = manager.allocate_blocks(1)

        manager.attach_blocks(seq, block_ids, state_slot=1)

        self.assertEqual(seq.state_slot, 1)
        self.assertEqual(manager.used_state_slots, {1})
        self.assertEqual(list(manager.free_state_slots), [0])

    def test_attach_blocks_accepts_preallocated_state_slot(self):
        manager = BlockManager(num_blocks=4, block_size=4, max_num_seqs=2)
        slot = manager.allocate_state_slot()
        seq = Sequence([1, 2, 3, 4], SamplingParams())

        manager.attach_blocks(seq, manager.allocate_blocks(1), state_slot=slot)

        self.assertEqual(seq.state_slot, slot)
        self.assertEqual(manager.used_state_slots, {slot})
        manager.deallocate(seq)
        self.assertIn(slot, manager.free_state_slots)

    def test_attach_blocks_seeds_prefix_hashes(self):
        manager = BlockManager(
            num_blocks=4, block_size=4, max_num_seqs=2, enable_prefix_caching=True
        )
        seq = Sequence(list(range(8)), SamplingParams())
        block_ids = manager.allocate_blocks(2)

        manager.attach_blocks(seq, block_ids)

        first = manager.blocks[block_ids[0]]
        second = manager.blocks[block_ids[1]]
        self.assertEqual(first.token_ids, [0, 1, 2, 3])
        self.assertEqual(second.token_ids, [4, 5, 6, 7])
        self.assertEqual(manager.hash_to_block_id[first.hash], block_ids[0])
        self.assertEqual(manager.hash_to_block_id[second.hash], block_ids[1])

    def test_attach_blocks_skips_partial_last_block(self):
        manager = BlockManager(
            num_blocks=4, block_size=4, max_num_seqs=2, enable_prefix_caching=True
        )
        seq = Sequence([1, 2, 3, 4, 5], SamplingParams())
        block_ids = manager.allocate_blocks(2)

        manager.attach_blocks(seq, block_ids)

        self.assertEqual(len(manager.hash_to_block_id), 1)
        self.assertEqual(manager.blocks[block_ids[1]].hash, -1)

    def test_deallocate_blocks_frees_only_unreferenced(self):
        manager = BlockManager(num_blocks=4, block_size=4, max_num_seqs=2)
        block_ids = manager.allocate_blocks(2)
        manager.blocks[block_ids[0]].ref_count = 2

        freed = manager.deallocate_blocks(block_ids)

        self.assertEqual(freed, [block_ids[1]])
        self.assertIn(block_ids[0], manager.used_block_ids)
        self.assertEqual(manager.blocks[block_ids[0]].ref_count, 1)
        self.assertNotIn(block_ids[1], manager.used_block_ids)

    def test_deallocate_blocks_is_idempotent(self):
        manager = BlockManager(num_blocks=4, block_size=4, max_num_seqs=2)
        block_ids = manager.allocate_blocks(1)

        self.assertEqual(manager.deallocate_blocks(block_ids), block_ids)
        self.assertEqual(manager.deallocate_blocks(block_ids), [])
        self.assertEqual(len(manager.free_block_ids), 4)

    def test_pinned_block_is_not_reused_until_unpinned(self):
        manager = BlockManager(num_blocks=2, block_size=4, max_num_seqs=2)
        block_ids = manager.allocate_blocks(1)

        manager.pin_blocks(block_ids)
        manager.deallocate_blocks(block_ids)

        self.assertIn(block_ids[0], manager.used_block_ids)
        self.assertNotIn(block_ids[0], manager.free_block_ids)
        seq = Sequence([1] * 8, SamplingParams())
        self.assertEqual(manager.can_allocate(seq), -1)

        manager.unpin_blocks(block_ids)

        self.assertNotIn(block_ids[0], manager.used_block_ids)
        self.assertIn(block_ids[0], manager.free_block_ids)

    def test_nested_pins_require_matching_unpins(self):
        manager = BlockManager(num_blocks=2, block_size=4, max_num_seqs=2)
        block_ids = manager.allocate_blocks(1)

        manager.pin_blocks(block_ids)
        manager.pin_blocks(block_ids)
        manager.deallocate_blocks(block_ids)
        manager.unpin_blocks(block_ids)
        self.assertIn(block_ids[0], manager.used_block_ids)

        manager.unpin_blocks(block_ids)
        self.assertNotIn(block_ids[0], manager.used_block_ids)

    def test_pin_accepts_sequence_and_free_block_is_rejected(self):
        manager = BlockManager(num_blocks=4, block_size=4, max_num_seqs=2)
        seq = Sequence(list(range(8)), SamplingParams())
        manager.attach_blocks(seq, manager.allocate_blocks(2))

        manager.pin_blocks(seq)
        manager.deallocate_blocks(seq.block_table)
        for block_id in seq.block_table:
            self.assertIn(block_id, manager.used_block_ids)
        manager.unpin_blocks(seq)
        self.assertEqual(manager.used_block_ids, set())

        with self.assertRaises(ValueError):
            manager.pin_blocks([0])

    def test_pinned_prefix_block_is_not_a_cache_hit(self):
        manager = BlockManager(
            num_blocks=4, block_size=4, max_num_seqs=2, enable_prefix_caching=True
        )
        seq = Sequence(list(range(8)), SamplingParams())
        manager.attach_blocks(seq, manager.allocate_blocks(2))
        manager.pin_blocks(seq)
        manager.deallocate_blocks(seq.block_table)

        other = Sequence(list(range(8)), SamplingParams())
        self.assertEqual(manager.can_allocate(other), 0)


class SchedulerDetachTests(unittest.TestCase):
    def setUp(self):
        self.block_size = Sequence.block_size
        Sequence.block_size = 4

    def tearDown(self):
        Sequence.block_size = self.block_size

    def _prefilled_engine(self):
        engine = make_engine()
        seq = Sequence(list(range(4)), SamplingParams(max_tokens=8))
        engine.scheduler.add(seq)
        seqs, is_prefill = engine.scheduler.schedule()
        self.assertTrue(is_prefill)
        engine.scheduler.postprocess(seqs, [7], True)
        return engine, seq

    def test_detach_keeps_blocks(self):
        engine, seq = self._prefilled_engine()
        block_ids = list(seq.block_table)
        block_manager = engine.scheduler.block_manager
        self.assertTrue(block_ids)

        self.assertTrue(engine.scheduler.detach(seq.seq_id))

        self.assertEqual(list(engine.scheduler.waiting), [])
        self.assertEqual(list(engine.scheduler.running), [])
        self.assertEqual(seq.block_table, block_ids)
        for block_id in block_ids:
            self.assertIn(block_id, block_manager.used_block_ids)
        self.assertFalse(engine.scheduler.detach(seq.seq_id))

    def test_detach_can_deallocate(self):
        engine, seq = self._prefilled_engine()
        block_ids = list(seq.block_table)

        self.assertTrue(engine.scheduler.detach(seq.seq_id, deallocate=True))

        self.assertEqual(seq.block_table, [])
        for block_id in block_ids:
            self.assertNotIn(block_id, engine.scheduler.block_manager.used_block_ids)


class HeldPrefillTests(unittest.TestCase):
    def setUp(self):
        self.block_size = Sequence.block_size
        Sequence.block_size = 4

    def tearDown(self):
        Sequence.block_size = self.block_size

    def test_prefill_hold_keeps_blocks_until_release(self):
        engine = make_engine()
        result = engine.prefill(
            list(range(6)), SamplingParams(max_tokens=4), hold_blocks=True
        )

        seq_id = result["seq_id"]
        self.assertTrue(result["held"])
        self.assertIn(seq_id, engine._held)
        self.assertTrue(engine.scheduler.is_finished())
        block_ids = result["block_table"]
        self.assertTrue(block_ids)
        for block_id in block_ids:
            self.assertIn(block_id, engine.scheduler.block_manager.used_block_ids)

        self.assertTrue(engine.release_held(seq_id))
        self.assertFalse(engine.release_held(seq_id))
        for block_id in block_ids:
            self.assertNotIn(block_id, engine.scheduler.block_manager.used_block_ids)

    def test_prefill_without_hold_releases_blocks(self):
        engine = make_engine()
        result = engine.prefill(list(range(6)), SamplingParams(max_tokens=4))

        self.assertFalse(result["held"])
        self.assertEqual(engine.held_count(), 0)
        self.assertEqual(engine.scheduler.block_manager.used_block_ids, set())

    def test_prefill_with_prefix_attaches_given_blocks(self):
        engine = make_engine()
        block_manager = engine.scheduler.block_manager
        prefix_block_ids = block_manager.allocate_blocks(1)

        result = engine.prefill_with_prefix(
            list(range(10)),
            SamplingParams(max_tokens=4),
            prefix={"num_blocks": 1, "num_tokens": 4},
            prefix_block_ids=prefix_block_ids,
            kv_loaded=True,
            hold_blocks=False,
        )

        self.assertEqual(result["prefix_blocks"], 1)
        self.assertEqual(result["prefix_tokens"], 4)
        self.assertEqual(result["block_table"][0], prefix_block_ids[0])
        self.assertNotIn("import_kv_blocks", engine.model_runner.names())
        self.assertNotIn("import_state", engine.model_runner.names())
        self.assertEqual(engine.scheduler.block_manager.used_block_ids, set())

    def test_prefill_with_prefix_rejects_mismatched_block_count(self):
        engine = make_engine()
        block_ids = engine.scheduler.block_manager.allocate_blocks(2)
        with self.assertRaises(ValueError):
            engine.prefill_with_prefix(
                list(range(10)),
                SamplingParams(max_tokens=4),
                prefix={"num_blocks": 1, "num_tokens": 4},
                prefix_block_ids=block_ids,
                kv_loaded=True,
                hold_blocks=False,
            )

    def test_import_prefilled_blocks_resumes_decode(self):
        engine = make_engine()
        block_manager = engine.scheduler.block_manager
        prompt = list(range(8))
        token_ids = prompt + [9]
        block_ids = block_manager.allocate_blocks(2)

        seq_id, completion = engine.import_prefilled_blocks(
            token_ids, 8, block_ids, None, SamplingParams(max_tokens=4)
        )

        self.assertEqual(completion, [9])
        seq = next(s for s in engine.scheduler.waiting if s.seq_id == seq_id)
        self.assertEqual(seq.num_cached_tokens, 8)
        self.assertEqual(seq.block_table[:2], block_ids)
        self.assertEqual(len(seq.block_table), 3)
        self.assertEqual(seq.state_slot, 0)
        self.assertIn(0, block_manager.used_state_slots)

        updates, _ = engine.step_updates()
        self.assertEqual(updates[0][0], seq_id)

    def test_import_prefilled_blocks_uses_given_state_slot(self):
        engine = make_engine()
        block_manager = engine.scheduler.block_manager
        block_ids = block_manager.allocate_blocks(1)

        seq_id, _ = engine.import_prefilled_blocks(
            [1, 2, 3, 4, 5], 4, block_ids, 1, SamplingParams(max_tokens=4)
        )

        seq = next(s for s in engine.scheduler.waiting if s.seq_id == seq_id)
        self.assertEqual(seq.state_slot, 1)
        self.assertIn(1, block_manager.used_state_slots)

    def test_import_prefilled_blocks_requires_completion_token(self):
        engine = make_engine()
        block_ids = engine.scheduler.block_manager.allocate_blocks(1)
        with self.assertRaises(ValueError):
            engine.import_prefilled_blocks(
                [1, 2, 3, 4], 4, block_ids, None, SamplingParams(max_tokens=4)
            )


if __name__ == "__main__":
    unittest.main()
