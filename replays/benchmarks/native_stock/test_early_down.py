"""Validate the serial output guard used by the early projection experiment."""
import unittest

from check_early_down import differences


class Generation(unittest.TestCase):
    def test_first_changed_position(self):
        a = [(14, [10, 20, 30]), (21, [11, 12, 13]), (30, [1])]
        b = [(14, [10, 21, 31]), (21, [2, 12, 13]), (30, [1])]
        self.assertEqual(differences(a, a), [])
        self.assertEqual(differences(a, b), [(0, 1), (1, 0)])

    def test_malformed_panel(self):
        for b in ([], [(1, [0])], [(2, [0, 1])], [(2, [1, 2])]):
            with self.assertRaises(ValueError):
                differences([(2, [0])], b)
