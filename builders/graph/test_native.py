from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .ir import _digest, _package
from .native import collapse


class NativeRegionTest(unittest.TestCase):
    def setUp(self):
        nodes = [dict(op=op, args=args, shape=[2, 4]) for op, args in (
            ("input", []), ("relu", ["n0"]), ("mul", ["n1", "w0"]),
            ("add", ["n2", "n0"]), ("relu", ["n3"]))]
        self.graph = dict(version=1, dtype="bf16", constants={"w0": dict(offset=0, shape=[2, 4])}, nodes=nodes)
        self.sources = {k: "source-"+k for k in ("w0", "n0", "n1", "n2", "n3", "n4")}
        self.region = dict(nodes=["n1", "n2"], inputs=["w0", "n0"], operation="external")
        self.plan = dict(version=1, graph_sha256=_digest(self.graph), weights_sha256="a"*64,
                         library_sha256="b"*64, regions=[self.region])

    def test_order_and_edges(self):
        result, sources = collapse(self.graph, self.sources, self.plan)
        self.assertEqual(result["nodes"][1], dict(op="native", shape=[2, 4], args=["w0", "n0"],
                                                 operation="external"))
        self.assertEqual(result["nodes"][2]["args"], ["n1", "n0"])
        self.assertEqual(result["nodes"][3]["args"], ["n2"])
        self.assertEqual(sources["n1"], "source-n2")
        self.assertEqual(_digest(self.graph), self.plan["graph_sha256"])

    def test_incompatible_boundaries(self):
        for area in [dict(inputs=["n0"]), dict(inputs=["w0", "n0", "n0"]),
                     dict(nodes=["n0"]), dict(nodes=["n2", "n1"]), dict(nodes=["n1", "n4"])]:
            with self.subTest(area=area), self.assertRaises(ValueError):
                collapse(self.graph, self.sources, dict(self.plan, regions=[dict(self.region, **area)]))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            collapse(self.graph, self.sources, dict(self.plan, regions=[self.region]*2))
        self.graph["nodes"][3]["args"][1] = "n1"
        with self.assertRaisesRegex(ValueError, "identity"):
            collapse(self.graph, self.sources, self.plan)
        self.plan["graph_sha256"] = _digest(self.graph)
        with self.assertRaisesRegex(ValueError, "live value"):
            collapse(self.graph, self.sources, self.plan)

    @patch("builders.graph.ir.subprocess.run", side_effect=AssertionError("ran unverified code"))
    def test_staged_identity_before_inspection(self, run):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"library"
            path.write_bytes(b"changed")
            for key in ("weight", "library"):
                with self.assertRaisesRegex(ValueError, key+" identity"):
                    _package(self.graph, self.sources, [b"data"], root/"out", path, None, 1,
                             native=(path, self.plan))
                self.plan["weights_sha256"] = hashlib.sha256(b"data").hexdigest()
                self.assertEqual(list(root.iterdir()), [path])
