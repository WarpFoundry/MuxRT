"""Reject unmatched runs and reordered or serialized response pairs."""
from pathlib import Path
import unittest
from unittest.mock import patch

import check_grouped_phases as audit


class Comparison(unittest.TestCase):
    root = Path(__file__).resolve().parents[2]/"evidence/agent-mix/grouped-phases"

    def altered(self, name, change):
        read = audit.read

        def inject(directory, key):
            data = read(directory, key)
            if key == name and directory == self.root:
                change(data)
            return data

        with patch.object(audit, "read", inject):
            return audit.check(self.root)

    def test_evidence(self):
        self.assertEqual(set(audit.check(self.root)), {"bf16", "nvfp4"})

    def test_reject(self):
        def first(run):
            return run["trials"][0][0]["rows"][0]

        for engine, change in [
            ("native", lambda run: first(run)["widths"].__setitem__(0, 1)),
            ("native", lambda run: first(run)["tokens"].__setitem__(-1, -1)),
            ("native", lambda run: run["trials"][1][1]["rows"].reverse()),
            ("native", lambda run: run["trials"].pop()),
            ("native", lambda run: run["files"].pop("config.json")),
            ("vllm", lambda run: run["runtime"].update(speculative=True)),
            ("vllm", lambda run: run["runtime"].update(quantization="awq")),
            ("vllm", lambda run: first(run)["us"].__setitem__(0, float("nan"))),
        ]:
            with self.subTest(engine=engine, change=change), self.assertRaises(ValueError):
                self.altered("bf16-"+engine+"-group", change)


if __name__ == "__main__":
    unittest.main()
