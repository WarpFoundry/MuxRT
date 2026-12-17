"""Check turn attribution without a device or a service process."""
import io
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from decode_load import run

from generation_timing import intervals, projected_stop


def example():
    timing = dict(grant_ms=24, width=2, run_ns=15000000, steps=[
        dict(forward_ns=9000000, commit_ns=100, sample_ns=200, end_ns=10000000),
        dict(forward_ns=4000000, commit_ns=0, sample_ns=0, end_ns=14500000)])
    rows = {f"0-0-{i}": dict(turns=[5], phases=["decode_layers"], turn_ms=[26],
                            commits=[[1, 65]], timings={}) for i in range(2)}
    rows["0-0-0"]["timings"]["5"] = timing
    rows["0-0-2"] = dict(turns=[5], phases=["cache_wait"], turn_ms=[26],
                          commits=[[0, None]], waits=[0], timings={})
    return dict(rows=rows)


class TimingTest(unittest.TestCase):
    def test_stream_and_terminal_delivery(self):
        events = [(0, [dict(id="0-0-0", input=dict(max_new_tokens=2)),
                       dict(id="1-0-0", input=dict(stream=True, max_new_tokens=2))])]
        frames = [dict(id="1-0-0", delta=dict(index=0, token_id=2)),
                  dict(id="0-0-0", ok=dict(token_ids=[1, 3]), first_dispatch_ms=1, plan="x"),
                  dict(id="1-0-0", ok=dict(token_ids=[2, 4]), first_dispatch_ms=2, plan="y")]

        def replay(rows):
            raw = b"".join(json.dumps(r).encode() + b"\n" for r in rows)
            return run(SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(raw)), events)

        for enabled in ("0", "1"):
            with patch.dict(os.environ, MUXRT_MEASURE_WORKER_STEPS=enabled):
                result = replay(frames)
                self.assertEqual(result["rows"]["1-0-0"]["tokens"], [2, 4])
                self.assertEqual(len(result["rows"]["1-0-0"]["us"]), 2)
                self.assertEqual(len(result["rows"]["0-0-0"]["us"]), 1)
                with self.assertRaises(ValueError):
                    replay(frames[:-1])
                with self.assertRaises(ValueError):
                    replay([dict(id="1-0-0", error="failed")])
                with self.assertRaises(ValueError):
                    replay([frames[0], frames[1], frames[1]])

    def test_projected_stop_uses_only_known_costs(self):
        prefix = [4, 9, 13, 20]
        for final in (21, 40):
            self.assertEqual(projected_stop(dict(ends_ms=prefix + [final], grant=34)), 4)
            self.assertIsNone(projected_stop(dict(ends_ms=prefix + [final], grant=35)))
        self.assertIsNone(projected_stop(dict(ends_ms=prefix, grant=34)))
        self.assertIsNone(projected_stop(dict(ends_ms=[4, 9, 13, 19, 30], grant=30)))

    def test_partial_forward_prices_the_entire_token(self):
        sample = example()
        sample["cap"] = "auto"
        for i in range(2):
            row = sample["rows"][f"0-0-{i}"]
            row["turns"].extend([7, 9])
            row["turn_ms"].extend([5, 15])
            row["commits"].extend([[0, 65], [2, 67]])
            row["phases"].extend(["decode_layers", "decode"])
        timings = sample["rows"]["0-0-0"]["timings"]
        timings["7"] = dict(width=2, grant_ms=24, run_ns=4500000,
                            steps=[dict(forward_ns=4000000, commit_ns=0, sample_ns=0, end_ns=4500000)])
        timings["9"] = dict(width=2, grant_ms=24, run_ns=12000000, steps=[
            dict(forward_ns=7000000, commit_ns=100, sample_ns=100, end_ns=8000000),
            dict(forward_ns=3000000, commit_ns=100, sample_ns=100, end_ns=12000000)])
        rows = list(intervals(sample, 24))
        self.assertEqual([r["resumed"] for r in rows], [False, True, True])
        timings["9"]["grant_ms"] = 23  # 8 elapsed + (4+4+7) full cost
        with self.assertRaisesRegex(ValueError, "full token allowance"):
            list(intervals(sample, 24))

    def test_reject_spurious_early_return(self):
        sample = example()
        sample["cap"] = "auto"
        sample["rows"]["0-0-0"]["timings"]["5"]["guarded"] = True
        with self.assertRaisesRegex(ValueError, "early return"):
            list(intervals(sample, 24))

    def test_partial_batch(self):
        turn, = intervals(example(), 24)
        self.assertEqual(turn["attempts"], 2)
        self.assertEqual(turn["outside"], 11)
        self.assertEqual(turn["forward"], 13)
        self.assertAlmostEqual(turn["commit"] + turn["sample"] + turn["other"], 2)

    def test_reject_invalid_intervals(self):
        for fault in ("duplicate", "missing", "overlap", "host", "width", "grant", "continued", "tokens", "blocked"):
            with self.subTest(fault=fault):
                sample = example()
                rows = list(sample["rows"].values())
                timing = rows[0]["timings"]["5"]
                if fault == "duplicate":
                    rows[1]["timings"]["5"] = timing
                elif fault == "missing":
                    rows[0]["timings"].clear()
                elif fault == "overlap":
                    timing["steps"][1]["end_ns"] = 11000000
                elif fault == "host":
                    timing["run_ns"] = 27000000
                elif fault == "width":
                    timing["width"] = 3
                elif fault == "grant":
                    timing["grant_ms"] = 30
                elif fault == "continued":
                    timing["grant_ms"] = 20
                elif fault == "tokens":
                    rows[1]["commits"][0][0] = 2
                else:
                    rows[2]["timings"]["5"] = timing
                with self.assertRaises(ValueError):
                    list(intervals(sample, 24))


if __name__ == "__main__":
    unittest.main()
