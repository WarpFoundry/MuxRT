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
