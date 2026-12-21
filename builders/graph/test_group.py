import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .batch import digest, sha
from .group import group


class Group(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.worker = root/"worker"
        self.worker.write_bytes(b"installed")
        self.out = root/"group"
        self.sources = [root/"first", root/"second"]
        self.tasks = ["first", "second"]
        self.plan = dict(version=1, execution_plan={}, state_spec={}, workspace_bytes=1024)
        for source in self.sources:
            pkg = source/"package"
            pkg.mkdir(parents=True)
            (pkg/"worker").write_bytes(b"untrusted")
            (pkg/"weights.bin").write_bytes(source.name.encode())
            graph = dict(dtype="bf16", generation="greedy", prefix=dict(fallback=None),
                         nodes=[dict(shape=[128])])
            target = dict(native_worker="worker", max_sessions=1, session_mib={"$device": 1},
                          work_mib={"$device": 16}, resident_mib={"cpu:0": 256, "$device": 449},
                          execution_plan={}, state_spec={}, worker_options=dict(graph=graph))
            manifest = dict(model="graph", tasks=["forward"], abi=1, files=["weights.bin", "worker"],
                            targets=dict(cuda=target))
            (pkg/"muxrt_model.json").write_text(json.dumps(manifest))
            (source/"deploy.json").write_text(json.dumps(dict(
                models=[dict(path="package", device="gpu", prewarm=False)])))
            (source/"mapping.json").write_text(json.dumps(dict(
                graph_sha256=digest(graph), weights_sha256=sha(pkg/"weights.bin"), workspace_bytes=1024)))

    def build(self):
        with patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=json.dumps(self.plan))):
            group(self.sources, self.out, self.tasks, self.worker)

    def test_package(self):
        self.build()
        pkg = self.out/"package"
        self.assertEqual((pkg/"worker").read_bytes(), b"installed")
        self.assertEqual((pkg/"weights1.bin").read_bytes(), b"second")
        target = json.loads((pkg/"muxrt_model.json").read_bytes())["targets"]["cuda"]
        self.assertEqual((target["max_sessions"], target["resident_mib"]["$device"]), (2, 449))
        with self.assertRaises(FileExistsError):
            self.build()

    def test_fail_closed(self):
        self.tasks[1] = "first"
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.build()
        self.tasks[1] = "second"
        self.plan["workspace_bytes"] += 1
        with self.assertRaisesRegex(ValueError, "workspace"):
            self.build()
        self.plan["workspace_bytes"] -= 1
        (self.sources[1]/"package/weights.bin").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "weight digest"):
            self.build()
        self.assertFalse(self.out.exists())
