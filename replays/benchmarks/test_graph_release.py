import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from .graph_release import outputs, verify


class InstalledGraphTest(unittest.TestCase):
    def test_replies(self):
        inputs = {name: dict(max_new_tokens=2) for name in ("first", "repeat")}
        first = dict(id="first", ok=dict(token_ids=[3, 4]))
        repeat = dict(first, id="repeat")

        def read(*rows):
            return outputs("\n".join(map(json.dumps, rows)), inputs)

        self.assertEqual(read(repeat, first)["repeat"], [3, 4])
        for rows in [(first,), (first, first), (first, dict(repeat, id="other")),
                     (first, dict(id="repeat", error="failed"))]:
            with self.assertRaises(ValueError):
                read(*rows)
        for ids in ([3], [3, -1], [True, 4], [1.0, 2], "34"):
            with self.assertRaises(ValueError):
                read(first, dict(repeat, ok=dict(token_ids=ids)))

    def test_pair_checked_before_serving(self):
        import tempfile
        from builders.graph.batch import sha

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = {}
            for fmt in ("pt2", "onnx"):
                source = root/("graph."+fmt)
                source.write_text(fmt)
                sources[fmt] = source
                package = root/fmt/"package"
                package.mkdir(parents=True)
                (root/fmt/"mapping.json").write_text("map-"+fmt)
                (root/fmt/"deploy.json").write_text("{}")
                for name in ("weights.bin", "worker", "muxrt_model.json"):
                    (package/name).write_text(name)
                (root/fmt/"prefix-plan.json").write_text(json.dumps(dict(weights_sha256=sha(package/"weights.bin"))))
            files = ("package/worker", "package/weights.bin", "package/muxrt_model.json",
                     "deploy.json", "prefix-plan.json")
            tool = Path(__file__)
            receipt = dict(schema="decoder-pair-v1", host_sha256=sha(tool), planner_sha256=sha(tool),
                           planned_from="pt2", sources={k: sha(v) for k, v in sources.items()},
                           mappings={k: sha(root/k/"mapping.json") for k in sources},
                           files={k: sha(root/"pt2"/k) for k in files})
            (root/"pair.json").write_text(json.dumps(receipt))
            for name in (*files, "mapping.json"):
                path = root/"pt2"/name
                saved = path.read_bytes()
                path.write_bytes(saved+b" ")
                with self.subTest(name=name), patch("subprocess.run") as command:
                    with self.assertRaisesRegex(ValueError, "receipt mismatch|deployed weights|different"):
                        verify(tool, tool, sources, [1, 2], 2, pair=root)
                    command.assert_not_called()
                path.write_bytes(saved)

    def test_import_failure_cleans_private_cache(self):
        def fail(command, *, cwd, env, **kwargs):
            self.root = cwd
            cache = Path(env["MUXRT_CACHE"])
            self.assertEqual(cache.parent, cwd)
            cache.mkdir()
            (cache/"partial").write_text("unfinished")
            raise subprocess.CalledProcessError(1, command)

        path = Path(__file__)
        with patch("subprocess.run", side_effect=fail), self.assertRaises(subprocess.CalledProcessError):
            verify(path, path, dict(onnx=path, pt2=path), [1], 2)
        self.assertFalse(self.root.exists())

    def test_external_executable_identity(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            planner = Path(tmp)/"alternate producer"
            planner.write_bytes(b"first")
            source = Path(tmp)/"graph.onnx"
            source.touch()
            source.with_suffix(".pt2").touch()
            host = Path(__file__)

            def replace(command, **kwargs):
                self.assertEqual(command[:6], [planner, "decoder-v1", "--muxrt", host, "--graph", source])
                self.assertEqual(command[6], "--output")
                self.assertEqual(command[-1], "--feedback")
                planner.write_bytes(b"other")
            with patch("subprocess.run", side_effect=replace), self.assertRaisesRegex(ValueError, "optimizer changed"):
                verify(host, planner, dict(onnx=source, pt2=source.with_suffix(".pt2")), [1], 2, feedback=True)

    def test_strategy_is_explicit_and_must_stay_unchanged(self):
        import tempfile
        host = Path(__file__)
        sources = dict(onnx=host, pt2=host)
        with tempfile.TemporaryDirectory() as tmp:
            policy = Path(tmp)/"external policy"
            policy.write_bytes(b"initial")

            def replace(command, **kwargs):
                self.assertEqual(command[-6:], ["--propose-with", policy, "--search-with", policy,
                                                "--select-with", policy])
                policy.write_bytes(b"changed")

            with self.assertRaisesRegex(ValueError, "one strategy"):
                verify(host, host, sources, [1], 2, strategy=policy, feedback=True)
            with patch("subprocess.run", side_effect=replace), self.assertRaisesRegex(ValueError, "strategy changed"):
                verify(host, host, sources, [1], 2, strategy=policy)

    def test_imports_must_share_weights_and_match_their_plans(self):
        import hashlib
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            host = Path(tmp)/"host"
            host.write_bytes(b"host")
            host.with_name("muxrt-cuda-probe").touch()
            for fault in ("weights", "plan", "choice", "changed", "host"):
                def build(command, **kwargs):
                    target = command[7]
                    files = target/"package"
                    files.mkdir(parents=True)
                    (files/"worker").write_bytes(b"worker")
                    (files/"muxrt_model.json").write_bytes(b"{}")
                    data = b"other" if fault == "weights" and target.name == "pt2" else b"same"
                    (files/"weights.bin").write_bytes(data)
                    digest = hashlib.sha256(data).hexdigest()
                    for kind, file in (("plan", "prefix-plan.json"), ("choice", "plan-choice.json")):
                        value = "a"*64 if fault == kind else digest
                        (target/file).write_text(json.dumps(dict(weights_sha256=value)))
                    if target.name == "pt2" and fault == "changed":
                        (target.parent/"onnx/package/weights.bin").write_bytes(b"changed")
                    if fault == "host":
                        host.write_bytes(b"replaced")

                reason = {"weights": "different deployed weights", "changed": "package changed",
                          "host": "host or source changed"}.get(fault, fault+" does not match")
                path = Path(__file__)
                with self.subTest(fault=fault), patch("subprocess.run", side_effect=build):
                    with self.assertRaisesRegex(ValueError, reason):
                        verify(host, path, dict(onnx=path, pt2=path), [1, 2], 2, feedback=True)

    def test_serving_uses_only_the_separate_runtime(self):
        import hashlib
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            host = Path(tmp)/"importer"
            host.write_bytes(b"importer")
            runtime = Path(tmp)/"deployment"
            runtime.write_bytes(b"runtime")
            runtime.with_name("muxrt-cuda-probe").write_bytes(b"probe")

            def execute(command, **options):
                if command[1] == "decoder-v1":
                    self.assertEqual(command[3], host)
                    dest = command[7]
                    package = dest/"package"
                    package.mkdir(parents=True)
                    for name in ("weights.bin", "worker", "muxrt_model.json"):
                        (package/name).write_bytes(b"test")
                    digest = hashlib.sha256(b"test").hexdigest()
                    (dest/"prefix-plan.json").write_text(json.dumps(dict(weights_sha256=digest)))
                    return
                self.assertEqual(command[0].read_bytes(), b"runtime")
                self.assertEqual(options["env"]["PATH"], str(command[0].parent))
                self.assertEqual({f.name for f in command[0].parent.iterdir()}, {"deployment", "muxrt-cuda-probe"})
                data = [json.dumps(dict(id=name, ok=dict(token_ids=[1, 2]))) for name in ("first", "repeat")]
                return subprocess.CompletedProcess(command, 0, stdout="\n".join(data))

            with patch("subprocess.run", side_effect=execute), patch(
                    __package__+".graph_release.stream", return_value=([], [])) as stream:
                result = verify(host, host, dict(onnx=host, pt2=host), [3], 2, runtime_host=runtime)
            self.assertEqual([call.args[0].name for call in stream.call_args_list], ["deployment"]*2)
            for field, data in (("host", b"runtime"), ("probe", b"probe"), ("import_host", b"importer")):
                self.assertEqual(result[field+"_sha256"], hashlib.sha256(data).hexdigest())
