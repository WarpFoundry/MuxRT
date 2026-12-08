"""Exercise multi-output Python buffer binding without a device driver."""

import ctypes
import sys
import unittest
from array import array
from pathlib import Path
from threading import Lock
from unittest.mock import Mock

_REPO = Path(__file__).resolve().parents[2]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from plugins.devices.intel_npu.graph_context import Buffer, Graph, _BorrowedOutput


class GraphBuffers(unittest.TestCase):
    def setUp(self):
        self.graph = Graph.__new__(Graph)
        self.graph.ports = {
            k: {"dtype": "int32", "shape": [2, 2], "direction": d}
            for k, d in [("x", "input"), ("a", "output"), ("b", "output")]
        }
        self.graph.handle = None
        self.graph.lock = Lock()
        self.graph.generation = 0
        self.graph.library = Mock()

        def copy(handle, buffers, count):
            self.assertEqual(count, 3)
            payload = ctypes.string_at(buffers[0].data, buffers[0].bytes)
            for dest in buffers[1:]:
                ctypes.memmove(dest.data, payload, len(payload))

        self.graph.library.muxrt_graph_run.side_effect = copy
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

        self.graph.library.muxrt_graph_run.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "failed submission"):
            self.graph({"x": span})
        span.release()
        source.append(11)

    def test_borrowed_port_lifetime_and_independent_copy(self):
        bound = {key: (ctypes.c_int * 4)() for key in ("a", "b")}

        def run(handle, buffers, count):
            # Native graph snapshots all inputs before it updates the output ports.
            payload = ctypes.string_at(buffers[0].data, buffers[0].bytes)
            for port in buffers[1:]:
                address = ctypes.addressof(bound[port.name.decode()])
                ctypes.memmove(address, payload, port.bytes)
                if port.data:
                    ctypes.memmove(port.data, address, port.bytes)
                else:
                    port.data = address

        self.graph.library.muxrt_graph_run.side_effect = run
        inputs = {"x": self.values}
        dest = {"b": self.values}
        self.assertEqual(
            self.graph.staging_bytes(inputs, outputs=dest, borrow_outputs=["a"]), 0
        )
        result = self.graph(inputs, outputs=dest, borrow_outputs=["a"])
        port = result["a"]
        saved = port.copy()
        with self.assertRaisesRegex(ValueError, "both a destination"):
            self.graph(inputs, outputs=dest, borrow_outputs=["b"])
        self.assertEqual(self.graph({"x": port})["a"], self.values)
        with self.assertRaisesRegex(ValueError, "expired"):
            self.graph({"x": port})
        with self.assertRaisesRegex(ValueError, "expired"):
            port.copy()
        self.assertEqual(saved, self.values)
        self.assertEqual(self.graph.library.muxrt_graph_run.call_count, 2)

    def test_reject_incompatible_borrow_before_submit(self):
        producer = Graph.__new__(Graph)
        producer.lock = Lock()
        producer.generation = 1
        for dtype, shape in [("uint32", [2, 2]), ("int32", [4])]:
            port = _BorrowedOutput(producer, {"dtype": dtype, "shape": shape}, Buffer(bytes=16))
            with self.assertRaisesRegex(ValueError, "layout"):
                self.graph({"x": port})
        self.graph.library.muxrt_graph_run.assert_not_called()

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
        self.graph.library.muxrt_graph_run.assert_not_called()
        separate = {"a": storage[:4], "b": storage[4:]}
        result = self.graph({"x": self.values}, outputs=separate)
        self.assertEqual(result["a"].tolist(), result["b"].tolist())


if __name__ == "__main__":
    unittest.main()
