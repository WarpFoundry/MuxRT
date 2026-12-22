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
        with patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=json.dumps(self.plan))) as inspect:
            group(self.sources, self.out, self.tasks, self.worker)
            self.assertEqual([json.loads(c.kwargs["input"])["max_sessions"] for c in inspect.call_args_list], [2, 2])

    def test_package(self):
        self.build()
        pkg = self.out/"package"
        self.assertEqual((pkg/"worker").read_bytes(), b"installed")
        self.assertEqual((pkg/"weights1.bin").read_bytes(), b"second")
        target = json.loads((pkg/"muxrt_model.json").read_bytes())["targets"]["cuda"]
        self.assertEqual((target["max_sessions"], target["resident_mib"]["$device"]), (2, 449))
        with self.assertRaises(FileExistsError):
            self.build()

    def test_each_decoder_owns_its_shared_prefill_storage(self):
        for source in self.sources:
            path = source/"package/muxrt_model.json"
            manifest = json.loads(path.read_bytes())
            target = manifest["targets"]["cuda"]
            graph = target["worker_options"]["graph"]
            graph["constants"] = {k: dict(shape=[512, 1024]) for k in ("a", "b", "c")}
            graph["prefix"]["linear_providers"] = {
                k: dict(decode_layout="packed", prefill="cublas", decode="native",
                        **({"prefill_storage": "shared"} if k != "c" else {}))
                for k in graph["constants"]}
            target["resident_mib"]["$device"] = 451
            path.write_text(json.dumps(manifest))
            mapping = source/"mapping.json"
            mapping.write_text(json.dumps(dict(json.loads(mapping.read_bytes()), graph_sha256=digest(graph))))
        with self.assertRaisesRegex(ValueError, "resident"):
            self.build()
        self.assertFalse(self.out.exists())
        self.plan["prefill_weight_bytes"] = 2 << 20
        self.build()
        target = json.loads((self.out/"package/muxrt_model.json").read_bytes())["targets"]["cuda"]
        self.assertEqual(target["resident_mib"]["$device"], 453)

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
