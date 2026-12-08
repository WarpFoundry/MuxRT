"""Local packages on one queue can use separate Python environments."""

import json
import sys
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tests.integration.service import ROOT

sys.path.insert(0, str(ROOT / "products/muxrt/tools"))
import catalog


class ModelInterpretersTest(unittest.TestCase):
    def test_row_launchers_coexist_with_the_default(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            deployment = root / "deployment.json"
            first = root / "venv-python"
            first.symlink_to(sys.executable)
            rows = [{"path": "a", "worker_python": first.name},
                    {"path": "b", "worker_python": "another-python"}, {"path": "c"}]
            deployment.write_text(json.dumps({"models": rows}))
            args = Namespace(models=[], deployment=deployment, python=sys.executable)
            gpu = "cuda:example"
            resources = {gpu: 2048}
            queues = {gpu: {"ready": True, "provider": "cuda"}}

            def candidates(folder, model_args, *_):
                plan = {"id": folder.name, "compute": [gpu], "plugin": "package", "options": {}}
                return [({"package": {"program": model_args.python}}, [plan])], []

            with patch.object(catalog, "discover", return_value=(resources, queues, [], {})), \
                    patch.object(catalog, "local_candidates", side_effect=candidates):
                result = catalog.build(args)
            plugins = {p["id"]: p["plugin"] for p in result["plans"]}
            self.assertEqual(len(set(plugins.values())), 3)
            programs = {model: result["plugins"][plugin]["program"] for model, plugin in plugins.items()}
            self.assertEqual(programs, {"a": str(first), "b": str(root / "another-python"), "c": sys.executable})
            self.assertEqual(plugins["c"], "package")
            self.assertEqual(args.python, sys.executable)
