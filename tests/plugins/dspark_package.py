"""Check that a resident DSpark release can carry a legacy draft overlay."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class GraphPackage(unittest.TestCase):
    def test_legacy_overlay_uses_the_bundled_loader(self):
        bench = Path(__file__).resolve().parents[1] / "benchmarks/dspark/benchmark.py"
        with TemporaryDirectory() as tmp:
            src = Path(tmp)
            checkpoint, ops, overlay = (src / name for name in ("checkpoint", "ops", "overlay"))
            for directory in (checkpoint, ops, overlay):
                directory.mkdir()
            (checkpoint / "config.json").write_text('{"block_size": 7}')
            (overlay / "metadata.json").write_text('{"modules": {"lm_head": "head.pt"}}')
            (overlay / "head.pt").write_bytes(b"packed fixture")
            names = ["dense_verifier.py", "speculative_graph.py", "speculative_gdn.py", "torchao_weights.py"]
            for name in names:
                (ops / name).write_text("# " + name)
            dest = src / "release"
            subprocess.run([sys.executable, str(bench), "stage", "--output", str(dest),
                            "--target", str(checkpoint), "--draft", str(checkpoint),
                            "--graph-runtime", str(ops), "--draft-overlay", str(overlay)], check=True)
            manifest = json.loads((dest / "muxrt_model.json").read_text())
            self.assertTrue(set(names) <= set(manifest["files"]))
            self.assertEqual((dest / "torchao_weights.py").read_bytes(), (ops / "torchao_weights.py").read_bytes())
            self.assertIn("draft_operators/torchao/head.pt", manifest["files"])


if __name__ == "__main__":
    unittest.main()
