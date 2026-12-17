import gzip
import json
from pathlib import Path
import unittest

from check_interleaved_timings import audit
from interleaved_timings import unpack


def report(kind):
    root = Path(__file__).resolve().parents[2]/"evidence/agent-mix/bf16-matrix/alternate/interleaved-timings"
    with gzip.open(root/f"{kind}-first.json.gz") as f:
        return json.load(f)


class InterleavedTimings(unittest.TestCase):
    def test_checksum(self):
        with self.assertRaisesRegex(ValueError, "checksum"):
            unpack(bytes(1024), 3)

    def test_missing_bucket(self):
        data = report("panel")
        data["runs"][1]["panel"]["timings"][128] = [-1]*6+[0,0]
        with self.assertRaisesRegex(ValueError, "incomplete calibration"):
            audit(data)

    def test_long_direct_version(self):
        data = report("direct")
        for run in data["runs"]:
            if run["arm"]:
                table = run["direct"]
                table["tag"] = table["tag"].replace("64/4/3/bf16-short-v5/", "128/4/3/bf16-short-v6/")
                table["timings"].extend([[-1, -1, -1, 0, 0] for _ in range(256)])
        audit(data)
        data["runs"][1]["direct"]["timings"].pop()
        with self.assertRaisesRegex(ValueError, "wrong timing table"):
            audit(data)

    def test_wrong_worker(self):
        data = report("direct")
        data["runs"][2]["direct"]["worker"] = data["workers"][0]
        with self.assertRaisesRegex(ValueError, "wrong timing table"):
            audit(data)

    def test_changed_warmup_token(self):
        data = report("direct")
        data["runs"][3]["rows"][1][1] += 1
        with self.assertRaisesRegex(ValueError, "changed output"):
            audit(data)

    def test_wrong_reuse(self):
        data = report("direct")
        data["runs"][1]["direct"]["timings"][156][-2] -= 1
        with self.assertRaisesRegex(ValueError, "incomplete calibration"):
            audit(data)
