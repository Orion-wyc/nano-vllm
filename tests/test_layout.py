import unittest

import torch

from nanovllm.serving.layout import KVLayout, StateSpec


def make_tensors(
    block_size=4,
    layers=2,
    blocks=8,
    heads=2,
    dim=3,
    slots=3,
    dtype=torch.float32,
):
    kv_cache = torch.empty(2, layers, blocks, block_size, heads, dim, dtype=dtype)
    conv = torch.zeros(slots, 5, 2, dtype=dtype)
    recurrent = torch.zeros(slots, 2, 3, 2, dtype=torch.float32)
    return kv_cache, [("conv", conv), ("recurrent", recurrent)]


class KVLayoutTests(unittest.TestCase):
    def test_properties_from_tensors(self):
        kv_cache, states = make_tensors()
        layout = KVLayout.from_tensors(kv_cache, states, scope="test")

        self.assertEqual(layout.scope, "test")
        self.assertEqual(layout.block_size, 4)
        self.assertEqual(layout.num_kv_layers, 2)
        self.assertEqual(layout.num_kv_heads, 2)
        self.assertEqual(layout.head_dim, 3)
        self.assertEqual(layout.dtype_itemsize, 4)
        self.assertEqual(layout.num_blocks, 8)
        self.assertEqual(layout.num_state_slots, 3)
        self.assertEqual(layout.num_planes, 4)
        self.assertEqual(layout.plane_bytes, 4 * 2 * 3 * 4)
        self.assertEqual(layout.layer_stride, 8 * layout.plane_bytes)
        self.assertEqual(layout.kv_stride, 2 * layout.layer_stride)

    def test_block_segments_cover_all_planes(self):
        kv_cache, states = make_tensors()
        layout = KVLayout.from_tensors(kv_cache, states, scope="test")
        base = 1000
        plane = layout.plane_bytes
        layer_stride = layout.layer_stride
        kv_stride = layout.kv_stride

        block0 = layout.block_segments(0, base)
        self.assertIsInstance(block0, tuple)
        self.assertEqual(len(block0), layout.num_planes)
        self.assertEqual(
            [start for start, _ in block0],
            [
                base,
                base + layer_stride,
                base + kv_stride,
                base + kv_stride + layer_stride,
            ],
        )
        self.assertTrue(all(size == plane for _, size in block0))

        block1 = layout.block_segments(1, base)
        self.assertEqual(
            [start for start, _ in block1],
            [start + plane for start, _ in block0],
        )

    def test_block_segments_match_tensor_pointers(self):
        kv_cache, states = make_tensors()
        layout = KVLayout.from_tensors(kv_cache, states, scope="test")
        base = kv_cache.data_ptr()
        for block_id in (0, 3):
            segments = layout.block_segments(block_id, base)
            index = 0
            for kv in range(2):
                for layer in range(layout.num_kv_layers):
                    expected = kv_cache[kv, layer, block_id].data_ptr()
                    self.assertEqual(segments[index], (expected, layout.plane_bytes))
                    index += 1

    def test_state_segments_offsets(self):
        kv_cache, states = make_tensors()
        layout = KVLayout.from_tensors(kv_cache, states, scope="test")
        bases = {"conv": 10000, "recurrent": 20000}

        conv_bytes = 5 * 2 * 4
        recurrent_bytes = 2 * 3 * 2 * 4
        self.assertEqual(layout.state_specs[0].stride_bytes, conv_bytes)
        self.assertEqual(layout.state_specs[1].stride_bytes, recurrent_bytes)

        self.assertEqual(
            layout.state_segments(0, bases),
            ((10000, conv_bytes), (20000, recurrent_bytes)),
        )
        self.assertEqual(
            layout.state_segments(2, bases),
            (
                (10000 + 2 * conv_bytes, conv_bytes),
                (20000 + 2 * recurrent_bytes, recurrent_bytes),
            ),
        )
        self.assertEqual(
            layout.state_segments(1, [111, 222]),
            ((111 + conv_bytes, conv_bytes), (222 + recurrent_bytes, recurrent_bytes)),
        )

        conv, recurrent = states[0][1], states[1][1]
        actual = layout.state_segments(
            2, {"conv": conv.data_ptr(), "recurrent": recurrent.data_ptr()}
        )
        self.assertEqual(actual[0], (conv[2].data_ptr(), conv_bytes))
        self.assertEqual(actual[1], (recurrent[2].data_ptr(), recurrent_bytes))

    def test_state_tensors_accept_mapping(self):
        kv_cache, states = make_tensors()
        from_list = KVLayout.from_tensors(kv_cache, states, scope="test")
        from_dict = KVLayout.from_tensors(kv_cache, dict(states), scope="test")
        self.assertEqual(from_list, from_dict)
        self.assertEqual(from_list.fingerprint, from_dict.fingerprint)

    def test_layout_without_state(self):
        kv_cache, _ = make_tensors()
        layout = KVLayout.from_tensors(kv_cache, [], scope="test")
        self.assertEqual(layout.num_state_slots, 0)
        self.assertEqual(layout.state_specs, ())
        with self.assertRaises(ValueError):
            layout.state_segments(0, {})

    def test_fingerprint_is_stable(self):
        kv_cache, states = make_tensors()
        first = KVLayout.from_tensors(kv_cache, states, scope="test")
        other_cache, other_states = make_tensors()
        other_cache.fill_(1)
        second = KVLayout.from_tensors(other_cache, other_states, scope="test")

        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(len(first.fingerprint), 64)
        int(first.fingerprint, 16)

        reversed_specs = KVLayout.from_tensors(
            kv_cache, list(reversed(states)), scope="test"
        )
        self.assertEqual(first.fingerprint, reversed_specs.fingerprint)
        self.assertEqual(
            [spec.name for spec in first.state_specs],
            ["conv", "recurrent"],
        )
        self.assertEqual(
            [spec.name for spec in reversed_specs.state_specs],
            ["recurrent", "conv"],
        )

    def test_fingerprint_sensitivity(self):
        kv_cache, states = make_tensors()
        baseline = KVLayout.from_tensors(kv_cache, states, scope="test")

        other_block, _ = make_tensors(block_size=8)
        self.assertNotEqual(
            baseline.fingerprint,
            KVLayout.from_tensors(other_block, states, scope="test").fingerprint,
        )

        self.assertNotEqual(
            baseline.fingerprint,
            KVLayout.from_tensors(kv_cache, states, scope="other").fingerprint,
        )

        other_dtype, other_states = make_tensors(dtype=torch.bfloat16)
        self.assertNotEqual(
            baseline.fingerprint,
            KVLayout.from_tensors(other_dtype, other_states, scope="test").fingerprint,
        )

        _, more_states = make_tensors()
        more_states.append(("extra", torch.zeros(3, 2, dtype=torch.float32)))
        self.assertNotEqual(
            baseline.fingerprint,
            KVLayout.from_tensors(kv_cache, more_states, scope="test").fingerprint,
        )

    def test_direct_construction_computes_fingerprint(self):
        layout = KVLayout(
            scope="test",
            block_size=4,
            num_kv_layers=2,
            num_kv_heads=2,
            head_dim=3,
            dtype_itemsize=4,
            num_blocks=8,
            num_state_slots=0,
        )
        self.assertEqual(len(layout.fingerprint), 64)

        kv_cache, states = make_tensors()
        expected = KVLayout.from_tensors(kv_cache, states, scope="test")
        with self.assertRaises(ValueError):
            KVLayout(
                scope="test",
                block_size=4,
                num_kv_layers=2,
                num_kv_heads=2,
                head_dim=3,
                dtype_itemsize=4,
                num_blocks=8,
                num_state_slots=3,
                state_specs=expected.state_specs,
                fingerprint="deadbeef",
            )

    def test_invalid_kv_cache_shapes(self):
        kv_cache, states = make_tensors()
        with self.assertRaises(ValueError):
            KVLayout.from_tensors(kv_cache[0], states, scope="test")
        with self.assertRaises(ValueError):
            KVLayout.from_tensors(
                torch.empty(3, 2, 8, 4, 2, 3), states, scope="test"
            )
        with self.assertRaises(ValueError):
            KVLayout.from_tensors(
                torch.empty(2, 2, 8, 4, 0, 3), states, scope="test"
            )

        transposed = torch.empty(2, 2, 8, 4, 2, 2).transpose(4, 5)
        _, other_states = make_tensors()
        with self.assertRaises(ValueError):
            KVLayout.from_tensors(transposed, other_states, scope="test")

    def test_invalid_state_tensors(self):
        kv_cache, _ = make_tensors()
        with self.assertRaises(ValueError):
            KVLayout.from_tensors(
                kv_cache,
                [
                    ("a", torch.zeros(3, 2)),
                    ("b", torch.zeros(4, 2)),
                ],
                scope="test",
            )
        with self.assertRaises(ValueError):
            KVLayout.from_tensors(kv_cache, [("a", torch.zeros(3))], scope="test")
        with self.assertRaises(ValueError):
            KVLayout.from_tensors(kv_cache, [("a", torch.zeros(0, 2))], scope="test")
        with self.assertRaises(ValueError):
            KVLayout.from_tensors(kv_cache, [("", torch.zeros(3, 2))], scope="test")
        with self.assertRaises(TypeError):
            KVLayout.from_tensors(kv_cache, [("a", "not-a-tensor")], scope="test")

    def test_segment_range_and_bases_validation(self):
        kv_cache, states = make_tensors()
        layout = KVLayout.from_tensors(kv_cache, states, scope="test")
        with self.assertRaises(ValueError):
            layout.block_segments(8, 0)
        with self.assertRaises(ValueError):
            layout.block_segments(-1, 0)
        with self.assertRaises(ValueError):
            layout.state_segments(3, {"conv": 0, "recurrent": 0})
        with self.assertRaises(ValueError):
            layout.state_segments(0, {"conv": 0})
        with self.assertRaises(ValueError):
            layout.state_segments(0, [0])

    def test_state_spec_validation(self):
        with self.assertRaises(ValueError):
            StateSpec(name="a", shape=(), dtype_itemsize=4, num_slots=1, stride_bytes=4)
        with self.assertRaises(ValueError):
            StateSpec(name="a", shape=(2,), dtype_itemsize=4, num_slots=0, stride_bytes=4)
        with self.assertRaises(ValueError):
            StateSpec(name="a", shape=(2,), dtype_itemsize=4, num_slots=1, stride_bytes=0)


if __name__ == "__main__":
    unittest.main()
