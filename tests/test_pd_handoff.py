import dataclasses
import json
import unittest
from types import SimpleNamespace

import torch

from nanovllm.serving.kv_registry import (
    LiveKVRegistry,
    merge_registration_segments,
)
from nanovllm.serving.layout import KVLayout
from nanovllm.serving.pd_handoff import PDHandoff
from nanovllm.serving.te_worker import (
    DecodeTransfer,
    PrefillTransfer,
    build_pull_ranges,
)


class FakeTE:
    def __init__(self, fail=False):
        self.host = "10.0.0.1"
        self.rpc_port = 9000
        self.segment = "10.0.0.1:9000"
        self.generation = 11
        self.registered = []
        self.reads = []
        self.fail = fail

    def register(self, ptrs, sizes):
        self.registered.append((list(ptrs), list(sizes)))

    def read_with_notify(self, segment, ranges, notify):
        if self.fail:
            raise RuntimeError("transfer engine read failed")
        self.reads.append((segment, list(ranges), notify))
        return sum(item.length for item in ranges)


def make_world(
    block_size=4,
    layers=2,
    blocks=6,
    heads=2,
    dim=5,
    slots=4,
    fail=False,
):
    kv_cache = torch.empty(
        2, layers, blocks, block_size, heads, dim, dtype=torch.float32
    )
    conv = torch.zeros(slots, 5, 2, dtype=torch.float32)
    recurrent = torch.zeros(slots, 2, 3, 2, dtype=torch.float32)
    state_tensors = {"conv": conv, "recurrent": recurrent}
    layout = KVLayout.from_tensors(kv_cache, state_tensors, scope="test")
    te = FakeTE(fail=fail)
    registry = LiveKVRegistry(
        layout,
        te,
        kv_cache,
        state_tensors,
        "engine-p",
        rank=0,
    )
    return te, layout, registry, kv_cache, state_tensors


def make_handoff(
    te,
    layout,
    registry,
    *,
    blocks=(1, 2),
    state_slot=1,
    clock=None,
    notify_timeout_s=60.0,
):
    pinned = []
    unpinned = []
    kwargs = {}
    if clock is not None:
        kwargs["clock"] = clock
    prefill = PrefillTransfer(
        te,
        layout,
        registry,
        pin_blocks=lambda ids: pinned.append(tuple(ids)),
        unpin_blocks=lambda ids: unpinned.append(tuple(ids)),
        notify_timeout_s=notify_timeout_s,
        **kwargs,
    )
    handoff = prefill.handoff(
        transfer_id="xfer-1",
        remote_request_id="req-1",
        token_ids=list(range(9)),
        num_prompt_tokens=8,
        first_token=8,
        eos_token_id=99,
        block_ids=blocks,
        state_slot=state_slot,
    )
    return prefill, handoff, pinned, unpinned


class RegistrationAlignmentTests(unittest.TestCase):
    def test_merges_overlapping_aligned_regions(self):
        alignment = 1 << 20
        regions = merge_registration_segments(
            [(alignment + 128, 256), (alignment + 64, 1024)],
            alignment=alignment,
        )
        self.assertEqual(regions, ((alignment, alignment),))

    def test_keeps_disjoint_regions_separate(self):
        alignment = 1 << 20
        regions = merge_registration_segments(
            [(0, 128), (3 * alignment, 128)], alignment=alignment
        )
        self.assertEqual(
            regions, ((0, alignment), (3 * alignment, alignment))
        )

    def test_rejects_bad_alignment(self):
        with self.assertRaises(ValueError):
            merge_registration_segments([(0, 16)], alignment=3)


class LiveKVRegistryTests(unittest.TestCase):
    def test_registers_all_planes_and_states(self):
        te, layout, registry, kv_cache, state_tensors = make_world()

        self.assertEqual(registry.num_planes, layout.num_planes)
        self.assertEqual(registry.block_stride, layout.plane_bytes)
        self.assertEqual(registry.block_bytes, layout.plane_bytes)
        self.assertEqual(len(registry.plane_bases), layout.num_planes)
        self.assertEqual(registry.plane_bases[0], int(kv_cache[0, 0, 0].data_ptr()))
        self.assertEqual(registry.plane_bases[1], int(kv_cache[0, 1, 0].data_ptr()))
        self.assertEqual(registry.plane_bases[2], int(kv_cache[1, 0, 0].data_ptr()))

        self.assertEqual(len(te.registered), 1)
        ptrs, sizes = te.registered[0]
        regions = list(zip(ptrs, sizes))
        self.assertTrue(
            any(
                ptr <= int(kv_cache.data_ptr())
                and int(kv_cache.data_ptr()) + int(kv_cache.nbytes) <= ptr + size
                for ptr, size in regions
            )
        )
        for tensor in state_tensors.values():
            self.assertTrue(
                any(
                    ptr <= int(tensor.data_ptr())
                    and int(tensor.data_ptr()) + int(tensor.nbytes) <= ptr + size
                    for ptr, size in regions
                )
            )
        self.assertEqual(registry.state_bytes, sum(registry.state_slot_bytes))

        metadata = registry.agent_metadata()
        self.assertEqual(metadata.segment, te.segment)
        self.assertEqual(metadata.fingerprint, layout.fingerprint)
        self.assertEqual(metadata.generation, te.generation)
        self.assertEqual(metadata.planes_base, registry.plane_bases)
        self.assertEqual(metadata.state_bases, registry.state_bases)
        self.assertEqual(metadata.state_bytes, registry.state_bytes)

    def test_register_is_idempotent(self):
        te, _, registry, _, _ = make_world()
        registry.register()
        self.assertEqual(len(te.registered), 1)

    def test_rejects_layout_shape_mismatch(self):
        _, layout, _, kv_cache, state_tensors = make_world()
        bad_layout = dataclasses.replace(
            layout, block_size=layout.block_size + 1, fingerprint=""
        )
        with self.assertRaises(ValueError):
            LiveKVRegistry(
                bad_layout,
                FakeTE(),
                kv_cache,
                state_tensors,
                "engine-p",
            )

    def test_rejects_state_shape_mismatch(self):
        _, layout, _, kv_cache, state_tensors = make_world()
        bad_tensors = dict(state_tensors)
        bad_tensors["conv"] = torch.zeros(4, 5, 3)
        with self.assertRaises(ValueError):
            LiveKVRegistry(layout, FakeTE(), kv_cache, bad_tensors, "engine-p")

    def test_rejects_missing_state_tensor(self):
        _, layout, _, kv_cache, state_tensors = make_world()
        bad_tensors = {"conv": state_tensors["conv"]}
        with self.assertRaises(ValueError):
            LiveKVRegistry(layout, FakeTE(), kv_cache, bad_tensors, "engine-p")


class HandoffSerializationTests(unittest.TestCase):
    def test_round_trip(self):
        te, layout, registry, _, _ = make_world()
        _, handoff, _, _ = make_handoff(te, layout, registry)

        restored = PDHandoff.from_dict(handoff.to_dict())
        self.assertEqual(restored.to_dict(), handoff.to_dict())
        self.assertEqual(restored.token_ids, handoff.token_ids)
        self.assertEqual(restored.remote_block_ids, [1, 2])

        restored_json = PDHandoff.from_json_bytes(handoff.to_json_bytes())
        self.assertEqual(restored_json.to_dict(), handoff.to_dict())
        params = json.loads(handoff.to_json())
        self.assertTrue(params["do_remote_prefill"])
        self.assertEqual(params["transfer_id"], "xfer-1")

    def test_from_dict_accepts_layout_fingerprint_alias(self):
        te, layout, registry, _, _ = make_world()
        _, handoff, _, _ = make_handoff(te, layout, registry)
        payload = handoff.to_dict()
        agent = payload["agent_metadata"]
        agent["layout_fingerprint"] = agent.pop("fingerprint")
        restored = PDHandoff.from_dict(payload)
        self.assertEqual(restored.layout_version, layout.fingerprint)

    def test_tampered_layout_version_is_rejected(self):
        te, layout, registry, _, _ = make_world()
        _, handoff, _, _ = make_handoff(te, layout, registry)
        payload = handoff.to_dict()
        payload["layout_version"] = "tampered"
        with self.assertRaises(ValueError):
            PDHandoff.from_dict(payload)

    def test_fingerprint_mismatch_stops_decode(self):
        te, layout, registry, _, _ = make_world()
        _, handoff, _, _ = make_handoff(te, layout, registry)
        other_agent = dataclasses.replace(
            handoff.agent_metadata, fingerprint="other-layout"
        )
        other = dataclasses.replace(
            handoff,
            layout_version="other-layout",
            agent_metadata=other_agent,
        )
        allocated = []
        decode = DecodeTransfer(
            te,
            layout,
            allocate_blocks=lambda count: allocated.append(count) or [1, 2],
        )
        with self.assertRaises(ValueError):
            decode.transfer(other)
        self.assertEqual(allocated, [])
        self.assertEqual(te.reads, [])


class BuildPullRangeTests(unittest.TestCase):
    def test_merges_contiguous_blocks_on_both_sides(self):
        te, layout, registry, _, _ = make_world()
        _, handoff, _, _ = make_handoff(te, layout, registry, blocks=(1, 2))
        plane = layout.plane_bytes

        ranges = build_pull_ranges(
            handoff,
            layout,
            [2, 3],
            2,
            local_planes_base=registry.plane_bases,
            local_state_bases=registry.state_bases,
        )
        kv_ranges = [item for item in ranges if item.kind == "block"]
        self.assertEqual(len(kv_ranges), layout.num_planes)
        for plane_index, item in enumerate(kv_ranges):
            self.assertEqual(item.length, 2 * plane)
            self.assertEqual(
                item.src,
                registry.plane_bases[plane_index] + 1 * plane,
            )
            self.assertEqual(
                item.dst,
                registry.plane_bases[plane_index] + 2 * plane,
            )
        self.assertEqual(len(ranges), layout.num_planes + 2)

    def test_splits_when_either_side_is_not_contiguous(self):
        te, layout, registry, _, _ = make_world()
        _, handoff, _, _ = make_handoff(te, layout, registry, blocks=(1, 3))
        plane = layout.plane_bytes

        ranges = build_pull_ranges(
            handoff,
            layout,
            [2, 4],
            2,
            local_planes_base=registry.plane_bases,
            local_state_bases=registry.state_bases,
        )
        kv_ranges = [item for item in ranges if item.kind == "block"]
        self.assertEqual(len(kv_ranges), 2 * layout.num_planes)
        self.assertTrue(all(item.length == plane for item in kv_ranges))
        self.assertEqual(kv_ranges[0].src, registry.plane_bases[0] + plane)
        self.assertEqual(kv_ranges[1].src, registry.plane_bases[0] + 3 * plane)

    def test_splits_when_local_stride_has_padding(self):
        te, layout, registry, _, _ = make_world()
        _, handoff, _, _ = make_handoff(te, layout, registry, blocks=(1, 2))
        plane = layout.plane_bytes

        ranges = build_pull_ranges(
            handoff,
            layout,
            [2, 3],
            2,
            local_planes_base=registry.plane_bases,
            local_state_bases=registry.state_bases,
            local_block_stride=2 * plane,
        )
        kv_ranges = [item for item in ranges if item.kind == "block"]
        self.assertEqual(len(kv_ranges), 2 * layout.num_planes)
        self.assertEqual(kv_ranges[0].dst, registry.plane_bases[0] + 4 * plane)
        self.assertEqual(kv_ranges[1].dst, registry.plane_bases[0] + 6 * plane)

    def test_default_bases_are_byte_offsets(self):
        te, layout, registry, _, _ = make_world()
        _, handoff, _, _ = make_handoff(te, layout, registry, blocks=(1, 2))
        ranges = build_pull_ranges(handoff, layout, [2, 3], 2)
        self.assertEqual(ranges[0].dst, 2 * layout.plane_bytes)

    def test_state_range_length_and_slot_offsets(self):
        te, layout, registry, _, _ = make_world()
        _, handoff, _, _ = make_handoff(
            te, layout, registry, blocks=(1, 2), state_slot=1
        )
        local_state_bases = [base + 4096 for base in registry.state_bases]

        ranges = build_pull_ranges(
            handoff,
            layout,
            [2, 3],
            2,
            local_planes_base=registry.plane_bases,
            local_state_bases=local_state_bases,
        )
        state_ranges = [item for item in ranges if item.kind == "state"]
        self.assertEqual(len(state_ranges), len(layout.state_specs))
        self.assertEqual(
            sum(item.length for item in state_ranges),
            registry.state_bytes,
        )
        for spec, remote_base, local_base, item in zip(
            layout.state_specs,
            registry.state_bases,
            local_state_bases,
            state_ranges,
        ):
            self.assertEqual(item.length, spec.stride_bytes)
            self.assertEqual(
                item.src, remote_base + 1 * spec.stride_bytes
            )
            self.assertEqual(
                item.dst, local_base + 2 * spec.stride_bytes
            )

    def test_rejects_block_count_mismatch(self):
        te, layout, registry, _, _ = make_world()
        _, handoff, _, _ = make_handoff(te, layout, registry, blocks=(1, 2))
        with self.assertRaises(ValueError):
            build_pull_ranges(handoff, layout, [1], 2)

    def test_rejects_out_of_range_local_block(self):
        te, layout, registry, _, _ = make_world()
        _, handoff, _, _ = make_handoff(te, layout, registry, blocks=(1, 2))
        with self.assertRaises(ValueError):
            build_pull_ranges(handoff, layout, [1, layout.num_blocks], 2)

    def test_rejects_missing_state_slot(self):
        te, layout, registry, _, _ = make_world()
        _, handoff, _, _ = make_handoff(te, layout, registry)
        with self.assertRaises(ValueError):
            build_pull_ranges(handoff, layout, [2, 3], -1)


class DecodeTransferTests(unittest.TestCase):
    def make_decode(self, te, layout, registry, **kwargs):
        defaults = {
            "allocate_blocks": lambda count: [4, 5],
            "allocate_state": lambda: 3,
            "local_planes_base": registry.plane_bases,
            "local_state_bases": registry.state_bases,
        }
        defaults.update(kwargs)
        return DecodeTransfer(te, layout, **defaults)

    def test_transfer_allocates_and_reads(self):
        te, layout, registry, _, _ = make_world()
        _, handoff, _, _ = make_handoff(te, layout, registry)
        decode = self.make_decode(te, layout, registry)

        result = decode.transfer(handoff)

        self.assertEqual(result.transfer_id, "xfer-1")
        self.assertEqual(result.local_block_ids, (4, 5))
        self.assertEqual(result.local_state_id, 3)
        self.assertEqual(
            result.nbytes,
            layout.num_planes * 2 * layout.plane_bytes + registry.state_bytes,
        )
        self.assertEqual(len(te.reads), 1)
        segment, ranges, notify = te.reads[0]
        self.assertEqual(segment, te.segment)
        self.assertEqual(len(ranges), len(result.ranges))
        self.assertEqual(notify[0], "xfer-1")
        payload = json.loads(notify[1])
        self.assertEqual(payload["type"], "pd_pull_done")
        self.assertEqual(payload["request_id"], "req-1")
        self.assertEqual(payload["bytes"], result.nbytes)
        self.assertEqual(payload["generation"], te.generation)

    def test_explicit_local_ids_are_used(self):
        te, layout, registry, _, _ = make_world()
        _, handoff, _, _ = make_handoff(te, layout, registry)
        decode = self.make_decode(te, layout, registry)

        result = decode.transfer(
            handoff, local_block_ids=[1, 2], local_state_id=1
        )
        self.assertEqual(result.local_block_ids, (1, 2))
        self.assertEqual(result.local_state_id, 1)

    def test_failure_releases_allocated_blocks(self):
        te, layout, registry, _, _ = make_world(fail=True)
        _, handoff, _, _ = make_handoff(te, layout, registry)
        released = []
        decode = self.make_decode(
            te,
            layout,
            registry,
            allocate_blocks=lambda count: [1, 2],
            release_blocks=lambda ids: released.append(tuple(ids)),
        )
        with self.assertRaises(RuntimeError):
            decode.transfer(handoff)
        self.assertEqual(released, [(1, 2)])

    def test_failure_does_not_release_caller_blocks(self):
        te, layout, registry, _, _ = make_world(fail=True)
        _, handoff, _, _ = make_handoff(te, layout, registry)
        released = []
        decode = self.make_decode(
            te,
            layout,
            registry,
            release_blocks=lambda ids: released.append(tuple(ids)),
        )
        with self.assertRaises(RuntimeError):
            decode.transfer(
                handoff, local_block_ids=[1, 2], local_state_id=1
            )
        self.assertEqual(released, [])


class PrefillTransferTests(unittest.TestCase):
    def test_notify_releases_exactly_once(self):
        te, layout, registry, _, _ = make_world()
        prefill, handoff, pinned, unpinned = make_handoff(
            te, layout, registry
        )
        self.assertEqual(pinned, [(1, 2)])
        self.assertEqual(prefill.num_pending, 1)

        decode = DecodeTransfer(
            te,
            layout,
            allocate_blocks=lambda count: [4, 5],
            allocate_state=lambda: 3,
            local_planes_base=registry.plane_bases,
            local_state_bases=registry.state_bases,
        )
        decode.transfer(handoff)
        _, _, notify = te.reads[0]

        self.assertTrue(prefill.handle_notify(SimpleNamespace(msg=notify[1])))
        self.assertFalse(prefill.handle_notify(SimpleNamespace(msg=notify[1])))
        self.assertEqual(unpinned, [(1, 2)])
        self.assertEqual(prefill.num_pending, 0)

    def test_stale_generation_notify_is_ignored(self):
        te, layout, registry, _, _ = make_world()
        prefill, handoff, _, unpinned = make_handoff(te, layout, registry)
        decode = DecodeTransfer(
            te,
            layout,
            allocate_blocks=lambda count: [4, 5],
            allocate_state=lambda: 3,
            local_planes_base=registry.plane_bases,
            local_state_bases=registry.state_bases,
        )
        decode.transfer(handoff)
        _, _, notify = te.reads[0]
        payload = json.loads(notify[1])
        payload["generation"] = handoff.target_generation + 1

        self.assertFalse(prefill.handle_notify(json.dumps(payload)))
        self.assertEqual(unpinned, [])
        self.assertTrue(prefill.handle_notify(notify[1]))
        self.assertEqual(unpinned, [(1, 2)])

    def test_timeout_releases_once(self):
        clock = [1000.0]
        te, layout, registry, _, _ = make_world()
        prefill, _, _, unpinned = make_handoff(
            te,
            layout,
            registry,
            clock=lambda: clock[0],
            notify_timeout_s=5.0,
        )
        self.assertEqual(prefill.release_timeout(), [])
        clock[0] = 1006.0
        self.assertEqual(prefill.release_timeout(), ["xfer-1"])
        self.assertEqual(prefill.release_timeout(), [])
        self.assertEqual(unpinned, [(1, 2)])
        self.assertEqual(prefill.num_pending, 0)

    def test_duplicate_transfer_id_is_rejected(self):
        te, layout, registry, _, _ = make_world()
        prefill, _, pinned, unpinned = make_handoff(te, layout, registry)
        with self.assertRaises(ValueError):
            prefill.handoff(
                transfer_id="xfer-1",
                remote_request_id="req-2",
                token_ids=[1, 2],
                num_prompt_tokens=2,
                first_token=2,
                eos_token_id=99,
                block_ids=[3],
                state_slot=1,
            )
        self.assertEqual(pinned, [(1, 2)])
        self.assertEqual(unpinned, [])

    def test_handoff_from_prefill_result(self):
        te, layout, registry, _, _ = make_world()
        prefill = PrefillTransfer(te, layout, registry)
        result = {
            "token_ids": [1, 2, 3, 4, 5],
            "num_prompt_tokens": 4,
            "block_table": [1, 2],
            "state_slot": 2,
        }
        handoff = prefill.handoff_from_result(
            result,
            transfer_id="xfer-result",
            remote_request_id="req-result",
            eos_token_id=99,
        )
        self.assertEqual(handoff.first_token, 5)
        self.assertEqual(handoff.remote_block_ids, [1, 2])
        self.assertEqual(handoff.remote_state_id, 2)
        self.assertEqual(handoff.block_size, layout.block_size)

    def test_handoff_accepts_prefill_result_positionally(self):
        te, layout, registry, _, _ = make_world()
        prefill = PrefillTransfer(te, layout, registry)
        result = {
            "token_ids": [1, 2, 3, 4],
            "num_prompt_tokens": 4,
            "block_ids": [1],
            "state_slot": 3,
        }
        handoff = prefill.handoff(
            result,
            transfer_id="xfer-positional",
            remote_request_id="req-positional",
            eos_token_id=99,
        )
        self.assertEqual(handoff.transfer_id, "xfer-positional")
        self.assertEqual(handoff.first_token, -1)
        self.assertEqual(handoff.remote_block_ids, [1])
        self.assertEqual(handoff.remote_state_id, 3)

    def test_state_slot_required_when_layout_has_state(self):
        te, layout, registry, _, _ = make_world()
        prefill = PrefillTransfer(te, layout, registry)
        with self.assertRaises(ValueError):
            prefill.handoff(
                transfer_id="xfer-no-state",
                remote_request_id="req",
                token_ids=[1, 2],
                num_prompt_tokens=2,
                first_token=2,
                eos_token_id=99,
                block_ids=[1],
                state_slot=-1,
            )


if __name__ == "__main__":
    unittest.main()
