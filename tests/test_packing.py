import unittest

import torch

from qwen1bit.packing import pack_signs, unpack_signs


class PackSignsTest(unittest.TestCase):
    def test_lsb_first_bit_order(self):
        first = torch.ones(1, 32, dtype=torch.int8)
        first[0, 0] = -1
        self.assertEqual(pack_signs(first).item(), 1)

        last = torch.ones(1, 32, dtype=torch.int8)
        last[0, 31] = -1
        self.assertEqual(pack_signs(last).item(), -(2**31))

    def test_every_bit_position(self):
        for j in range(32):
            signs = torch.ones(1, 32, dtype=torch.int8)
            signs[0, j] = -1
            word = 1 << j
            expected = word - (1 << 32) if word >= (1 << 31) else word
            self.assertEqual(pack_signs(signs).item(), expected)

    def test_all_negative_word(self):
        self.assertEqual(pack_signs(-torch.ones(1, 32, dtype=torch.int8)).item(), -1)

    def test_bfloat16_input(self):
        signs = torch.tensor([[1.0, -1.0, 1.0]], dtype=torch.bfloat16)
        packed = pack_signs(signs)
        self.assertEqual(packed.tolist(), [[0b010]])
        self.assertTrue(torch.equal(unpack_signs(packed, 3, torch.bfloat16), signs))

    def test_bit_order_across_word_boundary(self):
        signs = torch.ones(1, 33, dtype=torch.int8)
        signs[0, 32] = -1
        packed = pack_signs(signs)
        self.assertEqual(packed.tolist(), [[0, 1]])

    def test_output_is_contiguous_cpu_int32(self):
        packed = pack_signs(torch.ones(3, 33, dtype=torch.int8))
        self.assertEqual(packed.dtype, torch.int32)
        self.assertEqual(packed.device.type, "cpu")
        self.assertTrue(packed.is_contiguous())

    def test_round_trip(self):
        for cols in (0, 1, 31, 32, 33):
            signs = torch.randint(0, 2, (2, cols), dtype=torch.int8) * 2 - 1
            packed = pack_signs(signs)
            self.assertEqual(packed.shape, (2, (cols + 31) // 32))
            self.assertTrue(torch.equal(unpack_signs(packed, cols, torch.int8), signs))

    def test_unpack_default_dtype_is_bfloat16(self):
        packed = pack_signs(torch.tensor([[-1, 1, -1]], dtype=torch.int8))
        signs = unpack_signs(packed, 3)
        self.assertEqual(signs.dtype, torch.bfloat16)
        self.assertEqual(signs.tolist(), [[-1.0, 1.0, -1.0]])

    def test_pack_rejects_invalid_input(self):
        for bad in (torch.zeros(1, 2), torch.full((1, 2), 2), torch.ones(1, 1, 1)):
            with self.assertRaises(ValueError):
                pack_signs(bad)

    def test_unpack_rejects_invalid_columns(self):
        with self.assertRaises(ValueError):
            unpack_signs(torch.zeros(1, 1, dtype=torch.int32), -1)
        with self.assertRaises(ValueError):
            unpack_signs(torch.zeros(1, 2, dtype=torch.int32), 32)

    def test_unpack_rejects_non_2d_packed(self):
        with self.assertRaises(ValueError):
            unpack_signs(torch.zeros(4, dtype=torch.int32), 32)


if __name__ == "__main__":
    unittest.main()
