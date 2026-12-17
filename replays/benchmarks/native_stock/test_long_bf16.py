"""Reject mismatched responses, demand history and timing data in BF16 reports."""
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path
import unittest

import long_bf16
import long_bf16_trace


def load(name):
    path = Path(__file__).resolve().parents[2]/"evidence/agent-mix/shared-placement/long-bf16"
    with gzip.open(path/f"{name}.json.gz") as inp:
        return json.load(inp)


class LongPrefill(unittest.TestCase):
    def test_archives(self):
        with redirect_stdout(StringIO()):
            long_bf16.verify(load("cold"))
            long_bf16.verify(load("warm"))
            long_bf16_trace.verify(load("trace"))

    def test_missing_warmup(self):
        data = load("warm")
        data["runs"][0]["warmup"].pop()
        with self.assertRaises(ValueError):
            long_bf16.verify(data)

    def test_changed_token(self):
        data = load("cold")
        data["runs"][1]["results"][data["models"][0]][-1]["rows"][0]["tokens"][-1] += 1
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "changed output"):
            long_bf16.verify(data)

    def test_wrong_cache(self):
        data = load("trace")
        data["runs"][0]["tables"][0]["timings"][480][1] = -1
        with self.assertRaisesRegex(ValueError, "missing comparison"):
            long_bf16_trace.verify(data)

    def test_early_launch(self):
        data = load("trace")
        run = data["runs"][0]
        start = run["events"][1][3]
        run["activity"].append([start, start+10, "tile"])
        with self.assertRaisesRegex(ValueError, "speculative launch"):
            long_bf16_trace.verify(data)

    def test_unverified_restart(self):
        data = load("trace")
        run = data["runs"][1]
        run["activity"] = [row for row in run["activity"] if row[2] == "reference"]
        with redirect_stdout(StringIO()), self.assertRaises(ValueError):
            long_bf16_trace.verify(data)


if __name__ == "__main__":
    unittest.main()
