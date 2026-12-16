import unittest

from check_bf16_capacity import expected, parse, LAYERS, TILES


class CapacityTest(unittest.TestCase):
    def setUp(self):
        lines = ["gpu 12 0 36 33554432 test"]
        lines.extend(f"fallback {i} 0 {TILES}" for i in range(LAYERS))
        lines.append("mismatch 0")
        for p in range(8):
            lines.append(f"pass {p}")
            lines.extend(f"{op} {m} {k} {n} {b} {p+1}" for op, m, k, n, b in sorted(expected()))
        self.receipt = "\n".join(lines+["weights digest"])

    def test_skip_warmup(self):
        _, values = parse(self.receipt, "digest")
        self.assertEqual(len(values), 46)
        self.assertEqual(set(values.values()), {5})

    def test_bad_receipts(self):
        for old, new in (("mismatch 0", "mismatch 1"), ("weights digest", "weights other"),
                         ("fallback 2 0", "fallback 2 9999999"), ("pass 7", "pass 6"),
                         ("0 256 2\n", "0 256 nan\n"), ("1 32 5\n", "1 64 5\n")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                parse(self.receipt.replace(old, new), "digest")
