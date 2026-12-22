import unittest

from .graph_submit import LENGTHS, NEW, summarize


class SubmitTest(unittest.TestCase):
    def setUp(self):
        self.runs = {k: [] for k in ("plain", "counts", "events")}
        for i in range(18*len(LENGTHS)):
            stop = bool((i//len(LENGTHS)) % 2)
            plain = dict(ids=[1]*NEW, length=LENGTHS[i % len(LENGTHS)], stop=stop, remaining_ms=2)
            counts = dict(plain, captures=15, updates=15-int(i == 0), builds=int(i == 0),
                          launches=15, stops=14 if stop else 0)
            times = dict(capture=30, update=15, build=0, launch=5, stop=10 if stop else 0,
                         read=100, gpu=1500, gap=10)
            self.runs["plain"].append(plain)
            self.runs["counts"].append(counts)
            self.runs["events"].append(dict(counts, us=times))

    def test_exclude_warmup(self):
        self.runs["events"][0]["us"]["gpu"] = 10000
        self.assertEqual(summarize(self.runs)["16-free"]["gpu"], 1500)

    def test_changed_branch(self):
        self.runs["counts"][8]["launches"] -= 1
        with self.assertRaisesRegex(ValueError, "submission"):
            summarize(self.runs)

    def test_changed_output(self):
        self.runs["events"][9]["ids"] = [2]*NEW
        with self.assertRaisesRegex(ValueError, "output"):
            summarize(self.runs)

    def test_prefill_contamination(self):
        self.runs["events"][2]["us"]["read"] = 3000
        with self.assertRaisesRegex(ValueError, "timing"):
            summarize(self.runs)

    def test_missing_sample(self):
        self.runs["counts"].pop()
        with self.assertRaises(ValueError):
            summarize(self.runs)
