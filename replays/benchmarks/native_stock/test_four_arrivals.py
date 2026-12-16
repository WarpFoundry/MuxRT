import unittest

from check_four_arrivals import audit_row, audit_trial


def sample():
    trace = [["reserve_pages", 0, 1, 1, 2, None, 0],
             ["prefill", 0, 1, 3, 4, None, 304],
             ["prefill", 1, 1, 5, 6, None, 607]]
    trace += [["decode", 1, 1, 7+2*i, 8+2*i, None, 608+i] for i in range(63)]
    return dict(id=1, accepted=0, trace=trace, tokens=[1]*64)


class ArrivalTest(unittest.TestCase):
    def test_reservation(self):
        row = sample()
        audit_row(row, 607, "mixed")
        with self.assertRaisesRegex(ValueError, "reservation"):
            audit_row(row, 607, "chunk")

    def test_partial_prefill(self):
        row = sample()
        row["trace"][1][1] = 1
        with self.assertRaisesRegex(ValueError, "progress"):
            audit_row(row, 607, "mixed")
        row = sample()
        row["trace"][1][-1] = 303
        with self.assertRaisesRegex(ValueError, "progress"):
            audit_row(row, 607, "mixed")

    def test_missing_peer(self):
        row = sample()
        row["trace"][3][2] = 2
        with self.assertRaisesRegex(ValueError, "width"):
            audit_trial([([3]*607, 64)], {"rows": [row]}, 0, "mixed")
