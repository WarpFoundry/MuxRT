"""Verify the experimental route is confined to paired decode."""
from pathlib import Path
import unittest

from peer_fast import fast


class DualRoute(unittest.TestCase):
    source = (Path(__file__).resolve().parents[3]/"extensions/dense-cuda/full_window.cuh").read_text()

    def test_dual(self):
        for cached in (False, True):
            with self.subTest(cached=cached):
                src = fast(self.source, cached)
                self.assertIn("const bool dual=false;", src)
                section = src.split("if (boundary && n==2 && !compact) {")[1].split("if (!compact && n==1")[0]
                self.assertEqual(section.count("peer_vector<"), 2)
                self.assertIn("peer_down<inner><<<rows,32>>>", section)
                self.assertNotIn("gemm.product", section)
                self.assertEqual("peer_gate<h,2*inner>" in src, cached)
                self.assertEqual("peer_vector<h><<<inner,32>>>" in src, not cached)
                self.assertIn("if (decode && n==2 && b.pair_gate)", src)
                self.assertIn("fp4.product<true>(b.down.fp4,", src)
                self.assertIn("if (fused) split(reinterpret_cast<unsigned char*>(attention)", src)
                self.assertIn("project(b.down,middle,h,inner,probe,b.pair_down)", src)
