"""Check that the cold-load comparison keeps both orderings and worker results."""
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path
import unittest

from queue_prewarm import verify

REPORTS = (Path(__file__).resolve().parents[2] / "evidence/agent-mix/shared-placement"
           / "queue-prewarm")


def read(name):
    with gzip.open(REPORTS / (name + ".json.gz")) as inp:
        return json.load(inp)


class PrewarmReplay(unittest.TestCase):
    def setUp(self):
        self.data = read("fresh4")
        self.run = self.data["runs"][1]

    def test_reports(self):
        identities = {}
        for gap in ("4", "8"):
            for installed in (False, True):
                data = read(("installed" if installed else "fresh") + gap)
                self.assertIs(data["peer_installed"], installed)
                for field in ("catalog", "worker", "previous", "models"):
                    self.assertEqual(data[field], self.data[field])
                self.assertEqual(identities.setdefault(gap, data["candidate"]), data["candidate"])
                with redirect_stdout(StringIO()):
                    verify(data)
        self.assertNotEqual(identities["4"], identities["8"])

    def rejected(self):
        with self.assertRaises(ValueError), redirect_stdout(StringIO()):
            verify(self.data)

    def test_different_token(self):
        self.run["rows"][-1]["token"] += 1
        self.rejected()

    def test_no_peer(self):
        self.run["prewarm"] = "waiting"
        self.rejected()

    def test_overlapping_loads(self):
        first, peer = self.run["models"]
        self.run["loads"][peer][0] = self.run["loads"][first][1] - 1
        self.rejected()

    def test_missing_sample(self):
        self.run["gpu_memory"]["active_samples"] = 0
        self.rejected()

    def test_missing_request(self):
        self.run["rows"].pop()
        self.rejected()


if __name__ == "__main__":
    unittest.main()
