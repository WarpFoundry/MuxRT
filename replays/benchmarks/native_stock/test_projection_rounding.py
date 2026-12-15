"""Exercise both sides of every adjacent finite BF16 magnitude midpoint."""
import unittest

import torch

from live_projection import direct_bf16


class Rounding(unittest.TestCase):
    def check_midpoints(self, device):
        bits = torch.arange(0x7f7f, device=device, dtype=torch.int32)
        centers = ((bits << 16) | 0x8000).view(torch.float32).double()
        below = torch.nextafter(centers, torch.zeros_like(centers))
        above = torch.nextafter(centers, torch.full_like(centers, torch.inf))
        for sign in (0, 0x8000):
            for x, expected in ((below, bits), (centers, bits+(bits & 1)), (above, bits+1)):
                actual = direct_bf16(-x if sign else x).view(torch.int16)
                self.assertTrue(torch.equal(actual, (expected | sign).short()))

    def test_cpu(self):
        self.check_midpoints("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        self.check_midpoints("cuda")


if __name__ == "__main__":
    unittest.main()
