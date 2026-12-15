"""Check the higher precision reference leaves residual and packing operations intact."""
from pathlib import Path
import unittest

from wide_rms import wide


class WideRms(unittest.TestCase):
    source = (Path(__file__).resolve().parents[3]/"extensions/dense-cuda/full_window.cuh").read_text()

    def test_reductions(self):
        src = wide(self.source)
        self.assertEqual(src.count("double total=0;"), 2)
        self.assertIn("i<8;++i) total+=double(v[i])*double(v[i])", src)
        self.assertIn("i<12;++i) total+=double(vals[i/4][i%4])*double(vals[i/4][i%4])", src)
        for width in (8, 16):
            self.assertIn(f"__shared__ double sums[{width}]", src)
        for fragment in ("float scale=rsqrtf", "return pack_norm", "bf(vals[j][i])",
                         "v[i]+=float(residual[i])", "__shfl_xor_sync"):
            self.assertGreater(self.source.count(fragment), 0)
            self.assertEqual(src.count(fragment), self.source.count(fragment))
        self.assertEqual(src.split("__global__ void combine")[1], self.source.split("__global__ void combine")[1])

    def test_missing_kernel(self):
        with self.assertRaises(ValueError):
            wide(self.source.replace("void grouped_rms(", "void other("))
