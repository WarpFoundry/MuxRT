import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("offline NVFP4 reference needs numpy")

from down_reference import expand, rounded, unpack


class ReferenceTest(unittest.TestCase):
    def test_bf16_ties_to_even(self):
        x = np.array([1+1/256, 1+3/256, -1-1/256, -1-3/256])
        np.testing.assert_array_equal(expand(rounded(x)), [1, 1+1/64, -1, -1-1/64])

    def test_nibbles_and_group_scales(self):
        codes = np.array([[0xf1, 0xa3, 0x54, 0x86]*6], dtype="u1")
        scales = np.array([[56, 1, 126]], dtype="u1")
        block = [.5, -6, 1.5, -1, 2, 3, 4, 0]*2
        expected = np.concatenate([np.array(block)*s for s in (1, 2**-9, 448)])
        np.testing.assert_array_equal(unpack(codes, scales)[0], expected)

    def test_invalid_scale(self):
        for bad in (127, 128, 255):
            with self.assertRaises(ValueError):
                unpack(np.zeros((1, 8), dtype="u1"), np.array([[bad]], dtype="u1"))
