"""Load a package-owned ABI worker and checkpoint on the host without a model adapter."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from tests.integration.service import ROOT


def trial():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "arbitrary-name"
        source.mkdir()
        for name in ["worker.py", "weights.json"]:
            shutil.copyfile(ROOT / "tests/fixtures/linear" / name, source / name)
        target = {
            "python_worker": "worker.py",
            "worker_options": {"weights": "@release/weights.json"},
            "context": 2,
            "chunk": 1,
            "resident_mib": {"$device": 24},
            "work_mib": {"$device": 1},
            "session_mib": {"$device": 1},
        }
        manifest = {
            "abi": 1,
            "tasks": ["embedding"],
            "files": ["worker.py", "weights.json"],
            "targets": {"linux-host": target},
        }

        def catalog():
            (source / "muxrt_model.json").write_text(json.dumps(manifest))
            return subprocess.run(
                [
                    sys.executable,
                    ROOT / "products/muxrt/tools/catalog.py",
                    source,
                    "--device",
                    "cpu:0",
                ],
                env=dict(os.environ, MUXRT_CATALOG_ADAPTERS=str(root / "absent.py")),
                capture_output=True,
                text=True,
            )

        built = catalog()
        assert built.returncode == 0, built.stderr
        path = root / "catalog.json"
        path.write_text(built.stdout)
        (plan,) = json.loads(built.stdout)["plans"]
        assert plan["context"] == 2 and plan["chunk"] == 1
        request = {
            "id": "probe",
            "model": plan["model"],
            "task": "embedding",
            "input": {"vectors": [[1, 0, 0], [0, 1, 0]]},
        }
        output = subprocess.check_output(
            [ROOT / "target/release/muxrt", "run", path],
            input=json.dumps(request) + "\n",
            text=True,
        )
        assert json.loads(output)["ok"]["vectors"] == [[1, 0], [0, 1]], output
        target["python_worker"] = "missing.py"
        invalid = catalog()
        assert invalid.returncode and "script in the target release" in invalid.stderr


if __name__ == "__main__":
    trial()
