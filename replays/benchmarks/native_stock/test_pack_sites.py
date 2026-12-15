"""Ensure single-site workers and per-request comparisons remain isolated."""
import unittest

from check_pack_sites import divergence, transitions, verify_sites
from direct_pack import COMPARE, intervention


class SiteTests(unittest.TestCase):
    def test_only_assignment_changes(self):
        self.assertEqual(intervention("both"), COMPARE)
        for site, scale in (("gate", 224), ("down", 64)):
            code = intervention(site)
            condition = f"if(global=={scale}.f) "
            self.assertIn(condition+"pair=ref;", code)
            self.assertEqual(code.replace(condition, ""), COMPARE)
        with self.assertRaises(KeyError):
            intervention("other")

    def test_unique_projection(self):
        values = {"model.layers.24.mlp.down_proj.input_global_scale": 64.,
                  "model.layers.8.mlp.gate_proj.input_global_scale": 224.,
                  "model.layers.8.mlp.up_proj.input_global_scale": 224.}
        verify_sites(values)
        with self.assertRaises(ValueError):
            verify_sites(dict(values, extra=64.))
        with self.assertRaises(ValueError):
            verify_sites(dict(values, extra=224.))
        values.popitem()
        with self.assertRaises(ValueError):
            verify_sites(values)

    def test_individual_repeats(self):
        a, b, c = (1, 0), (1, 16), (0, 0)
        self.assertEqual(transitions([{a, b}, {a}, {b}, {a, c}]),
                         {a: "1101", b: "1010", c: "0001"})

    def test_stop_boundary(self):
        for candidate, stage in (([0, 1, 3], "first"), ([1, 0, 3], "later"),
                                 ([1, 2, 0], "after_stop"), ([1, 2, 3], None)):
            self.assertEqual(divergence(candidate, [1, 2, 3], {2, 4}), stage)
