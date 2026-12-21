import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .graph_panel import completion
from .graph_quality import digest, questions


class PanelTests(unittest.TestCase):
    def test_template(self):
        source = ("<|im_start|>user\nQ\nA. first\nB. second\nReply with the letter only.<|im_end|>\n"
                  "<|im_start|>assistant\n<think>\n\n</think>\n\nThe correct answer is (")
        self.assertEqual(completion(source), "Q\nA. first\nB. second\nThe correct answer is (")
        with self.assertRaises(ValueError):
            completion(source + "A")

    def test_converted_panel_preserves_labels_and_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            panel, target, original = (root/name for name in ("panel", "target", "original"))
            tokenizer = root/"tokenizer.json"
            tokenizer.write_bytes(b"new")
            rows = [dict(id=1, answer="A", choices=2)]
            base = dict(prefix="old", data="data", rows=rows, letters=dict(A=1, B=2))
            original.write_bytes(gzip.compress(json.dumps(base).encode()))
            labels = dict(base, original="old", template="plain-completion-v1",
                          tokenizer=digest(tokenizer), letters=dict(A=3, B=4))
            panel.write_text(json.dumps(dict(labels, rows=[dict(rows[0], tokens=[5])])))
            labels.update(prefix=digest(panel))
            target.write_bytes(gzip.compress(json.dumps(labels).encode()))
            with patch("replays.benchmarks.graph_quality.LABELS", original):
                self.assertEqual(questions(panel, root, target), [[5]])
                tokenizer.write_bytes(b"other")
                with self.assertRaisesRegex(ValueError, "matching tokenizer"):
                    questions(panel, root, target)
                labels["rows"][0]["answer"] = "B"
                target.write_bytes(gzip.compress(json.dumps(labels).encode()))
                with self.assertRaisesRegex(ValueError, "frozen questions"):
                    questions(panel, root, target)
