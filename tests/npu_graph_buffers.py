"""Exercise multi-output Python buffer binding without a device driver."""

import ctypes
import sys
import unittest
from array import array
from pathlib import Path
from threading import Lock
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins"))
from devices.intel_npu.graph_context import Graph


class GraphBuffers(unittest.TestCase):
    def setUp(self):
        self.graph = Graph.__new__(Graph)
        self.graph.ports = {
            k: {"dtype": "int32", "shape": [2, 2], "direction": d}
            for k, d in [("x", "input"), ("a", "output"), ("b", "output")]
        }
        self.graph.handle = None
        self.graph.lock = Lock()
        self.graph.library = Mock()

        def copy(handle, buffers, count):
            self.assertEqual(count, 3)
            payload = ctypes.string_at(buffers[0].data, buffers[0].bytes)
            for dest in buffers[1:]:
                ctypes.memmove(dest.data, payload, len(payload))

        self.graph.library.edge_graph_run.side_effect = copy
        self.values = array("i", [1, 2, 3, 4])

    def test_partial_binding_and_readonly_input(self):
        x = memoryview(self.values).toreadonly()
        outputs = {"a": self.values}
        self.assertEqual(self.graph.staging_bytes({"x": x}, outputs=outputs), 16)
        result = self.graph({"x": x}, outputs=outputs)
        self.assertIs(result["a"], self.values)
        self.assertIsNot(result["b"], self.values)
        self.assertEqual(result["b"], self.values)
        self.assertEqual(list(outputs), ["a"])
        self.assertEqual(self.graph.staging_bytes({"x": self.values}), 32)
        self.assertEqual(
            self.graph.staging_bytes({"x": self.values}, outputs=result), 0
        )

    def test_borrows_offset_view_and_releases_export_after_error(self):
        source = array("i", [0, 7, 8, 9, 10])
        span = memoryview(source)[1:].toreadonly()
        expected = source.buffer_info()[0] + source.itemsize

        def fail(handle, buffers, count):
            self.assertEqual(buffers[0].data, expected)
            return b"failed submission"

        self.graph.library.edge_graph_run.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "failed submission"):
            self.graph({"x": span})
        span.release()
        source.append(11)

    def test_bad_destinations_never_submit(self):
        storage = memoryview(array("i", range(8)))
        for outputs in [
            {"x": self.values},
            {"a": storage[:4].toreadonly()},
            {"a": storage[::2]},
            {"a": storage[:3]},
            {"a": storage[:4], "b": storage[2:6]},
            {"a": storage[:4].cast("B").cast("i", [1, 4])},
            {"a": array("f", range(4))},
        ]:
            with self.subTest(outputs=outputs):
                for bind in [self.graph.staging_bytes, self.graph]:
                    with self.assertRaises(ValueError):
                        bind({"x": self.values}, outputs=outputs)
        self.graph.library.edge_graph_run.assert_not_called()
        separate = {"a": storage[:4], "b": storage[4:]}
        result = self.graph({"x": self.values}, outputs=separate)
        self.assertEqual(result["a"].tolist(), result["b"].tolist())


if __name__ == "__main__":
    unittest.main()
