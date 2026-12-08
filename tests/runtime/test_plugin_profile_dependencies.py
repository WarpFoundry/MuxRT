"""The selected installed plugin owns its profiling dependencies."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

SCRIPT = Path(__file__).resolve().parents[2] / "src/platform/python/runtime/python_identity.py"


def probe(root, module):
    env = dict(os.environ, PYTHONPATH=str(root), MUXRT_PROFILE_MODULES="[]",
               MUXRT_PROFILE_ADAPTERS=json.dumps([module]))
    return json.loads(subprocess.check_output([sys.executable, SCRIPT, "--abi-worker"], env=env))


class PluginProfileDependencies(unittest.TestCase):
    def test_bundled_decoders_have_independent_dependency_sets(self):
        modules = probe(SCRIPT.parent.parent, "plugins.llm.decoding.dflash_block")["python_modules"]
        for helper in ("draft_cache", "tree_rows", "verification"):
            self.assertIn("plugins.llm.decoding." + helper, modules)
        self.assertNotIn("plugins.llm.decoding.dspark", modules)

    def test_selected_closure_with_cycles_and_inactive_providers(self):
        for zipped in (False, True):
            with self.subTest(zipped=zipped), TemporaryDirectory() as tmp:
                root = Path(tmp)
                package = root / "stage"
                package.mkdir()
                manifest = package / "muxrt-profile.json"
                entries = {"__init__": ["stage.shared"], "runner": ["stage.storage"],
                           "storage": ["stage.runner"], "unused": ["missing.provider"]}
                for name in ("__init__", "runner", "shared", "storage"):
                    (package / (name + ".py")).write_text("raise AssertionError('plugin imported')\n")

                def run():
                    manifest.write_text(json.dumps(entries))
                    if not zipped:
                        return probe(root, "stage.runner")
                    archive = root / "plugin.zip"
                    with ZipFile(archive, "w") as bundle:
                        for path in package.iterdir():
                            bundle.write(path, path.relative_to(root))
                    return probe(archive, "stage.runner")

                result = run()["python_modules"]
                self.assertEqual(set(result), {"stage.runner", "stage.shared", "stage.storage"})
                (package / "storage.py").write_text("raise AssertionError('storage changed')\n")
                self.assertNotEqual(run()["python_modules"]["stage.storage"], result["stage.storage"])
                entries["runner"] = ["missing.provider"]
                self.assertIsNone(run())
                entries["runner"] = "stage.storage"
                self.assertIsNone(run())
