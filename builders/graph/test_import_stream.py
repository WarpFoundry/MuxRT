"""Package live BF16 constants without retaining a second copy of the model."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import weakref

from .ir import SourceGraph, _stage_weights


class ImportStreamTest(unittest.TestCase):
    def graph(self, read):
        g = SourceGraph()
        x = g.input("x", [2, 2])
        dead, later, first = [g.bind(name, [2, 2], lambda n=name: read(n))
                              for name in ("dead", "later", "first")]
        g.emit("unused", "add", [x, dead])
        a = g.emit("a", "mul", [x, first])
        b = g.emit("b", "mul", [a, later])
        y = g.emit("y", "add", [b, first])
        return g.finish(y, stream=True)

    def test_check_each_weight_before_starting_the_next(self):
        for stream in (False, True):
            for tail in (3, 5):
                with self.subTest(stream=stream, tail=tail):
                    g = SourceGraph()
                    x = g.input("x", [2, 2])
                    w = g.bind_chunks("first", [2, 2], lambda: iter((bytes(4), bytes(tail))))
                    v = g.bind("later", [2, 2], lambda: self.fail("read past invalid extent"))
                    y = g.emit("y", "mul", [g.emit("a", "add", [x, w]), v])
                    with self.assertRaisesRegex(ValueError, "first: wrong BF16 extent"):
                        list(g.finish(y, stream=stream)._chunks())

    def test_weight_view_keeps_other_readers(self):
        g = SourceGraph()
        x = g.input("x", [4, 4])
        w = g.bind("w", [4, 4], lambda: bytes(32))
        view = g.emit("view", "transpose", [w])
        head = g.emit("head", "matmul", [x, view])
        first = g.emit("add", "add", [head, view])
        graph = g.finish(g.emit("mul", "mul", [first, view]))
        self.assertEqual([n["op"] for n in graph.nodes], ["input", "linear", "transpose", "add", "mul"])
        self.assertEqual([n["args"][-1] for n in graph.nodes[1:]], ["w0", "w0", "n2", "n2"])
        self.assertEqual(len(graph.weights), 32)

    def test_projection_row_limit_preserves_matmul(self):
        g = SourceGraph()
        x = g.input("x", [65536, 4])
        w = g.bind("w", [7, 4], lambda: bytes(56))
        view = g.emit("view", "transpose", [w])
        graph = g.finish(g.emit("head", "matmul", [x, view]))
        self.assertEqual([n["op"] for n in graph.nodes], ["input", "transpose", "matmul"])

    def test_only_one_live_conversion(self):
        calls, refs = [], []

        def read(name):
            self.assertTrue(all(ref() is None for ref in refs))
            calls.append(name)
            data = memoryview({"first": b"a"*8, "later": b"b"*8}[name])
            refs.append(weakref.ref(data))
            return data

        result = self.graph(read)
        self.assertEqual(calls, [])
        self.assertEqual([v["offset"] for v in result.constants.values()], [0, 8])
        self.assertEqual(result.nodes[-1]["args"], ["n2", "w0"])
        expected = b"a"*8+b"b"*8
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"weights.bin"
            self.assertEqual(_stage_weights(result._chunks(), path), (16, hashlib.sha256(expected).hexdigest()))
            self.assertEqual(path.read_bytes(), expected)
        self.assertEqual(calls, ["first", "later"])
        self.assertTrue(all(ref() is None for ref in refs))

    @patch("builders.graph.ir.subprocess.run")
    def test_partial_output_is_never_published(self, run):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/"deployment"
            result = self.graph(lambda name: bytes(8 if name == "first" else 7))
            with self.assertRaisesRegex(ValueError, "later: wrong BF16 extent"):
                result.package(dest, __file__)
            self.assertEqual(list(dest.parent.iterdir()), [])
            run.assert_not_called()

    @patch("builders.graph.ir.subprocess.run")
    def test_reject_plan_before_reading(self, run):
        result = self.graph(lambda _: self.fail("unexpected source read"))
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "graph_sha256"):
            result.package(Path(tmp)/"out", __file__, plan={"version": 1})
        run.assert_not_called()
