import unittest

from check_activity_trace import boundaries, split, union, window


class ActivityTest(unittest.TestCase):
    def test_union(self):
        self.assertEqual(union([(3, 8), (2, 5), (9, 12), (4, 5)]), 9)
        self.assertEqual(union([]), 0)

    def test_memory_overlap(self):
        events = [(1, 5, 0, 1, 1), (4, 4, 1, 42, 1), (7, 2, 2, 12, 0)]
        counts, times = window(events, ["matmul", "@copy", "@set"], 0, 10)
        self.assertEqual(times, {"matmul": 5})
        self.assertEqual(counts, dict(kernel=5, memory=3, copied=42, wall=10, gap=2, launches=1))

    def test_early_token_and_crossing(self):
        case = [([0], 3)]*2
        rows = [dict(ns=ns, tokens=[1, 2, 3]) for ns in ([1, 2, 7], [3, 8, 9])]
        trial = dict(width=2, size=1, rows=rows, start=10, end=19, kernels=[[1, 6, 0, 1, 1]])
        first, step = split(trial, ["kernel"], case)
        self.assertEqual((first[0]["kernel"], step[0]["kernel"], step[0]["tokens"]), (2, 4, 3))
        trial["kernels"][0][1] = 9
        with self.assertRaises(ValueError):
            split(trial, ["kernel"], case)
        rows[0]["ns"] = [1, 2, 3]
        with self.assertRaises(ValueError):
            boundaries(trial, case)
