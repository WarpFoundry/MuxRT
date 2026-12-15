import unittest

from check_four import measure
from staggered_panel import four_panel


class FourTest(unittest.TestCase):
    def setUp(self):
        self.panel = [[([1, 2], 64)]*4]
        rows = []
        for i in range(4):
            trace = [["prefill" if not j else "decode", 1, 4, 10*j+1, 10*j+10, None, j+2]
                     for j in range(64)]
            rows.append(dict(id=i+1, accepted=0, tokens=[0]*64, trace=trace))
        self.trials = [dict(rows=rows, wall_us=650)]

    def test_burst(self):
        rates, answers, steps = measure(self.panel, self.trials, True)
        self.assertEqual(rates, (8e6/10, 252e6/630, 256e6/650))
        self.assertEqual((len(answers), steps), (4, 63))

    def test_reject_partial_dispatch(self):
        self.trials[0]["rows"][2]["trace"][8][2] = 3
        with self.assertRaisesRegex(ValueError, "four-way decode"):
            measure(self.panel, self.trials, True)

    def test_reject_inconsistent_clock(self):
        self.trials[0]["wall_us"] = 639
        with self.assertRaisesRegex(ValueError, "wall time"):
            measure(self.panel, self.trials, True)

    def test_seed_required(self):
        with self.assertRaisesRegex(ValueError, "quality seed"):
            four_panel(None, None)
