"""Check projection order trace validation without a GPU."""
import unittest

from check_pack_order import counters, shapes


class PackOrder(unittest.TestCase):
    panel = [[([1]*32, 64), ([2]*600, 64)]]

    def sample(self):
        return {"mask": 2, "layers": [[[(72 if i == 35 else 1268)*2560, 9, 4, 1]
                                       for _ in range(2)] for i in range(36)]}

    def test_shapes(self):
        self.assertEqual(shapes(self.panel), {(1268, 72), (1267, 40)})
        totals = counters(self.sample(), 2, self.panel)
        self.assertEqual(totals, [[(1268*35+72)*2560, 324, 144, 36]]*2)

    def test_bad_counter(self):
        for index, value in enumerate((0, 2, 10, 5)):
            sample = self.sample()
            sample["layers"][32][1][index] = value
            with self.assertRaises(ValueError):
                counters(sample, 2, self.panel)

    def test_bad_mask_or_missing_projection(self):
        sample = self.sample()
        with self.assertRaises(ValueError):
            counters(sample, 3, self.panel)
        sample["layers"][2].pop()
        with self.assertRaises(ValueError):
            counters(sample, 2, self.panel)
