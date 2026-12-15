"""Guard paired timing denominators, arrivals and repeated quality cases."""
import unittest

from check_paired_stock import differences, measure
from check_paired_quality import missing


class PairedStock(unittest.TestCase):
    def setUp(self):
        self.panel = [[([1], 64), ([2, 3], 64)]]
        self.trials = [[dict(id=i+1, accepted=t, times=[t+1000+j*5000 for j in range(64)],
                             tokens=[9]*64) for i, t in enumerate((0, 250000))]]

    def test_rates(self):
        rates, streams = measure(self.trials, self.panel)
        self.assertEqual(rates, (2000, 200))
        self.assertEqual(differences(streams, [[9]*64, [9]*63+[10]]), [(0, 1, 63)])

    def test_arrival(self):
        self.trials[0][1]["accepted"] = 110000
        with self.assertRaisesRegex(ValueError, "arrival offset"):
            measure(self.trials, self.panel)

    def test_overlap(self):
        self.trials[0][0]["times"] = list(range(1, 65))
        with self.assertRaisesRegex(ValueError, "overlap"):
            measure(self.trials, self.panel)

    def test_duplicate(self):
        tasks = [[], [{"id": "same"}]*2]
        self.assertEqual(missing(tasks, set(), {(1, 0), (1, 1)}),
                         [(1, 0, "same"), (1, 1, "same")])
