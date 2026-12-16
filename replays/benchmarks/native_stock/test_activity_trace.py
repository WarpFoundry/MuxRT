import unittest

from check_tail_probes import check_probes
from burst_activity import attribute, intervals
from check_activity_trace import boundaries, split, union, window
from check_prefill_timeline import account


class ActivityTest(unittest.TestCase):
    def test_overlapped_launch(self):
        gpu = [(5, 12, "_ZN7cutlass_gemm", 1), (11, 15, "@copy", 16)]
        api = [(1, 7, "cudaLaunchKernel", 1), (4, 6, "cuLaunchKernel", 1),
               (13, 18, "cudaGraphLaunch", 2), (14, 22, "cudaStreamSynchronize", 2)]
        trial = dict(start=2, end=20)
        row = account(trial, gpu, api)
        self.assertEqual((row["launch_api"], row["exposed_launch"], row["sync_api"]), (10, 6, 6))
        self.assertEqual((row["kernel"], row["memory"], row["gap"], row["gemm"]), (7, 3, 8, 7))
        with self.assertRaisesRegex(ValueError, "missing host launches"):
            account(trial, gpu, [])

    def test_union(self):
        self.assertEqual(union([(3, 8), (2, 5), (9, 12), (4, 5)]), 9)
        self.assertEqual(union([]), 0)

    def test_memory_overlap(self):
        events = [(1, 5, 0, 1, 1), (4, 4, 1, 42, 1), (7, 2, 2, 12, 0)]
        counts, times = window(events, ["matmul", "@copy", "@set"], 0, 10)
        self.assertEqual(times, {"matmul": 5})
        self.assertEqual(counts, dict(kernel=5, memory=3, copied=42, wall=10, gap=2, launches=1,
                                     before=1, between=0, after=1))

    def test_gaps_clipped_at_boundary(self):
        events = [(1, 5, 0, 1, 1), (9, 4, 1, 42, 1)]
        counts, _ = window(events, ["matmul", "@copy"], 4, 10)
        self.assertEqual((counts["before"], counts["between"], counts["after"]), (0, 3, 0))

    def test_down_tile_cannot_replace_tail_check(self):
        events = [(i, 1, 0, blocks, 256) for i, blocks in enumerate((20, 152, 5120, 20))]
        trial = dict(width=1, size=512, kernels=list(reversed(events)))
        run = dict(names=["compare_projection"], trials=[trial])
        self.assertEqual(check_probes(run, 2560, 9728), [5120, 38912, 1310720, 5120])
        trial["kernels"] = events[:-1]
        with self.assertRaisesRegex(ValueError, "down checks"):
            check_probes(run, 2560, 9728)

    def test_first_only(self):
        case = [([0], 1)]*2
        rows = [dict(ns=[n], tokens=[1]) for n in (4, 9)]
        trial = dict(width=2, size=1, rows=rows, start=10, end=19, kernels=[[1, 7, 0, 1, 1]])
        self.assertEqual(boundaries(trial, case), (9, 9, 0))
        ((counts, times),) = split(trial, ["kernel"], case)
        self.assertEqual((counts["wall"], times["kernel"]), (9, 7))
        rows[0].update(ns=[4, 6], tokens=[1, 2])
        with self.assertRaises(ValueError):
            split(trial, ["kernel"], case)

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

    def test_isolated_burst_windows(self):
        panel = [[([1], 64)]*2]
        # The first row delivers twice before the second starts.
        rows = [dict(tokens=[1]*64, ns=list(range(start, start+64))) for start in (1, 3)]
        run = dict(trials=[rows], single=[[dict(tokens=[1], ns=[5])]*2],
                   starts=dict(single=[200], trials=[100]))
        spans = intervals(run, panel)
        self.assertEqual(spans, [(103, 166, "decode", 124), (200, 205, "first", 1)])
        data = [(201, 206, 1, 1, "restore"), (100, 105, 1, 1, "gemm"),
                (105, 108, 8, 1, "@copy"), (101, 103, 1, 1, "excluded")]
        totals = attribute(spans, data)
        self.assertEqual(totals["first"][1], {"restore": 4})
        self.assertEqual(totals["decode"][1], {"gemm": 2})
        self.assertEqual(totals["decode"][0]["memory"], 3)
        with self.assertRaises(ValueError):
            attribute(spans, data[1:])
        run["starts"]["single"] = [105]
        with self.assertRaises(ValueError):
            intervals(run, panel)
