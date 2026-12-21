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
