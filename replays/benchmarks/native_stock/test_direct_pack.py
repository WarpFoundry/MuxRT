"""Validate domain and reference checks independently of a CUDA worker."""
import unittest

from check_direct_pack import coverage, verify


class DirectPack(unittest.TestCase):
    def test_domain(self):
        self.assertEqual(coverage(64), 2024500)
        self.assertEqual(coverage(224), 1995556)

    def test_invalid_reference(self):
        for row in ([64, 0, 0, 0], [64, 100, 101, 0], [64, 100, 0, 1], [224, 100, 0, 0]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                verify([row], {"scale": 64})
