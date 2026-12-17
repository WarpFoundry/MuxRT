"""Check that the paired replay rejects invalid CUDA activity and service results."""
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path
import unittest

from terminal_attention import verify

REPORT = (Path(__file__).resolve().parents[2] / "evidence/agent-mix/shared-placement"
          / "terminal-attention/paired.json.gz")


class TerminalReplay(unittest.TestCase):
    def setUp(self):
        with gzip.open(REPORT) as inp:
            self.data = json.load(inp)
        model = self.data["models"][0]
        self.trials = self.data["runs"][-1]["results"][model]

    def reject(self):
        with redirect_stdout(StringIO()), self.assertRaises(ValueError):
            verify(self.data)

    def test_archive(self):
        with redirect_stdout(StringIO()):
            verify(self.data)

    def test_early_selection(self):
        self.trials[1]["attention"][-1][-1] += "TerminalQueries"
        self.reject()

    def test_missing_selection(self):
        for sample in self.trials:
            last = sample["attention"][-1]
            if "TerminalQueries" in last[-1]:
                last[-1] = sample["attention"][0][-1]
                self.reject()
                return
        self.fail("no selected queries")

    def test_missing_kernel(self):
        self.trials[-1]["attention"].pop(0)
        self.reject()

    def test_wrong_kv(self):
        self.trials[-1]["rows"][0]["trace"][0]["resources"]["cached_tokens"] -= 1
        self.reject()

    def test_changed_output(self):
        self.trials[0]["rows"][0]["tokens"][0] += 1
        self.reject()


if __name__ == "__main__":
    unittest.main()
