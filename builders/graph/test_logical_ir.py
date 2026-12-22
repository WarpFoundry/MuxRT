"""Data-only exchange does not invoke the worker or export a runtime."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .ir import Graph, _read_base


class LogicalIR(unittest.TestCase):
    def test_export_roundtrip_and_rejection(self):
        graph = Graph()
        graph.embedding("tokens", graph.weight("embedding", [4, 2], bytes(16)), 8)
        with TemporaryDirectory() as tmp, patch("subprocess.run", side_effect=AssertionError):
            root = Path(tmp)/"base"
            graph.export_ir(root)
            self.assertEqual({p.name for p in root.iterdir()}, {"graph.json", "weights.bin"})
            identity = graph.identity()
            self.assertEqual(_read_base(root, identity), (root, graph.logical_graph(), graph.sources))
            with self.assertRaises(FileExistsError):
                graph.export_ir(root)
            with self.assertRaises(ValueError):
                _read_base(root, dict(identity, weights_sha256="0"*64))
            path = root/"graph.json"
            record = json.loads(path.read_bytes())
            record["graph"]["nodes"][0]["shape"][0] += 1
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                _read_base(root, identity)

    def test_short_weight_stream_does_not_publish(self):
        graph = Graph()
        graph.embedding("tokens", graph.bind_chunks("weight", [4, 2], lambda: [bytes(8)]), 8)
        with TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            root = Path(tmp)/"base"
            try:
                graph.export_ir(root)
            finally:
                self.assertFalse(root.exists())
