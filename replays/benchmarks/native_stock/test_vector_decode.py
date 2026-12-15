"""Guard against comparing different workloads or hiding a slower decode."""
from pathlib import Path
import unittest
from unittest.mock import patch

import check_vector_decode as audit


class Comparison(unittest.TestCase):
    root = Path(__file__).resolve().parents[2]/"evidence/agent-mix/vector-decode"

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
        result = audit.check(self.root)
        for mode in ("bf16","nvfp4"):
            self.assertEqual(result[mode]["exact_choices"], 3072)
            self.assertEqual(result[mode]["exact_continuations"], 48)

    def test_reject(self):
        for mode in ("bf16","nvfp4"):
            for part, change in (
                ("paired", lambda run: run["files"].update({"config.json":"other"})),
                ("panel", lambda run: run["quality"][0].update(token=-1)),
                ("sequence", lambda run: run["quality"][0]["tokens"].pop()),
                ("vllm", lambda run: run["version"]["runtime"].update(speculative=True)),
                ("native-phase", lambda run: run.update(input_sha256="different")),
                ("vllm-phase", lambda run: run["runtime"].update(kv_dtype="torch.float32")),
                ("native-phase", lambda run: run["trials"][0][0]["us"].reverse()),
            ):
                with self.subTest(mode=mode, part=part), self.assertRaises(ValueError):
                    self.altered(mode+"-"+part, change)

    def test_slow_decode(self):
        def slow(run):
            for batch in run["samples"]:
                for row in batch:
                    row["seconds"] *= 2

        result = self.altered("nvfp4-paired", slow)
        self.assertFalse(result["nvfp4"]["both_stages_faster"])


if __name__ == "__main__":
    unittest.main()
