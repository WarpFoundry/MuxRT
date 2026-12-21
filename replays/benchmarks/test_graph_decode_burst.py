import unittest

from .graph_decode_burst import summarize


class DecodeBurstTest(unittest.TestCase):
    def setUp(self):
        self.frozen = [(i, [1]*((16, 128, 512)[i % 3]), [i]*16) for i in range(6, 30)]
        self.runs = []
        for fmt, capture in (("onnx", False), ("onnx", True), ("pt2", True), ("pt2", False)):
            samples = []
            for i, prompt, ids in self.frozen:
                sample = dict(case=i, length=len(prompt), ids=ids.copy(), remaining_ms=200)
                if capture:
                    sample.update(nodes=3000, launch_ms=[12, 9, 10, 11])
                else:
                    sample.update(direct_ms=11)
                samples.append(sample)
            self.runs.append(dict(frontend=fmt, capture=capture, samples=samples))

    def test_separate_first_warm_and_client_times(self):
        for row in summarize(self.runs, self.frozen).values():
            self.assertEqual(row, dict(first=12, direct=11, warm=10, speedup=1.1))

    def test_reject_wrong_trajectory_or_order(self):
        with self.assertRaises(ValueError):
            summarize(self.runs[::-1], self.frozen)
        self.runs[2]["samples"][0]["ids"][-1] += 1
        with self.assertRaisesRegex(ValueError, "history"):
            summarize(self.runs, self.frozen)

    def test_bad_repeat_cannot_hide_in_median(self):
        self.runs[1]["samples"][0]["launch_ms"][1] = -2
        with self.assertRaisesRegex(ValueError, "capture"):
            summarize(self.runs, self.frozen)

    def test_parallel_replay_requires_distinct_edges_and_equal_work(self):
        from .graph_decode_burst import compare_branches
        for run in self.runs:
            run["branches"] = run.pop("capture")
            for sample in run["samples"]:
                if run["branches"]:
                    sample.update(forks=900)
                else:
                    sample.update(nodes=3000, launch_ms=[15, 11, 12, 13])
        for row in compare_branches(self.runs, self.frozen).values():
            self.assertEqual(row, dict(serial=12, branches=10, speedup=1.2))
        sample = self.runs[2]["samples"][0]
        sample["nodes"] -= 1
        with self.assertRaisesRegex(ValueError, "kernel counts"):
            compare_branches(self.runs, self.frozen)
        sample["nodes"] += 1
        del sample["forks"]
        with self.assertRaisesRegex(ValueError, "independent branches"):
            compare_branches(self.runs, self.frozen)
