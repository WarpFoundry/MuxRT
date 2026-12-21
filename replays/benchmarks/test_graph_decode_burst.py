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

    def test_one_shot_checks_streams_trajectories_and_launch_count(self):
        from .graph_decode_burst import client_times
        runs = []
        for fmt, modes in (("onnx", ("direct", "streams", "capture")),
                           ("pt2", ("capture", "streams", "direct"))):
            for mode in modes:
                timing = dict(direct_ms=10)
                if mode == "capture":
                    timing = dict(nodes=3000, forks=450, launch_ms=[9])
                elif mode == "streams":
                    timing.update(overlaps=450)
                samples = [dict(case=i, length=len(prompt), ids=ids.copy(), first_ms=1,
                                remaining_ms=25 if mode == "capture" else 11, **timing)
                           for i, prompt, ids in self.frozen]
                runs.append(dict(frontend=fmt, mode=mode, samples=samples))
        for row in client_times(runs, self.frozen).values():
            self.assertEqual(row["capture"], dict(first=1, decode=25, gpu=9))
        with self.assertRaisesRegex(ValueError, "order"):
            client_times(runs[::-1], self.frozen)
        runs[2]["samples"][0]["launch_ms"] = [9, 8]
        with self.assertRaisesRegex(ValueError, "one branched"):
            client_times(runs, self.frozen)
        runs[2]["samples"][0]["launch_ms"] = [9]
        runs[4]["samples"][0]["overlaps"] = 0
        with self.assertRaisesRegex(ValueError, "stream mode"):
            client_times(runs, self.frozen)
        runs[4]["samples"][0]["overlaps"] = 450
        runs[5]["samples"][0]["ids"][0] += 1
        with self.assertRaisesRegex(ValueError, "history"):
            client_times(runs, self.frozen)

    def test_step_replay_accounts_for_every_update_or_rebuild(self):
        from .graph_decode_burst import client_times
        for run in self.runs:
            run["mode"] = "step" if run.pop("capture") else "direct"
            for sample in run["samples"]:
                sample.update(first_ms=2)
                if run["mode"] == "step":
                    del sample["launch_ms"]
                    sample.update(updates=14, rebuilds=1, forks=90, step_ms=10)
        result = client_times(self.runs, self.frozen, step=True)
        self.assertEqual(result[512]["step"]["decode"], 200)
        self.runs[1]["samples"][0]["rebuilds"] = 0
        with self.assertRaisesRegex(ValueError, "step replay"):
            client_times(self.runs, self.frozen, step=True)
