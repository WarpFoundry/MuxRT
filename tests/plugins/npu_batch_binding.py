"""Exercise independent-sample contracts without an NPU or installed driver."""

from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

_REPO = Path(__file__).resolve().parents[2]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from plugins.devices.intel_npu.device_plugin import bind_package


class BatchBinding(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.queue = dict(pci_id="test", graph_version="1.0")
        self.release = {}
        graphs = []
        for width in [1, 2]:
            name = f"w{width}.blob"
            path = Path(temp.name) / name
            with path.open("wb") as graph:
                graph.truncate(600 * 1024)
            self.release[name] = dict(source=path, sha256="unused")
            ports = {
                "x": dict(dtype="int8", direction="input", shape=[width, 3]),
                "y": dict(dtype="int16", direction="output", shape=[width, 2]),
            }
            graphs.append(
                dict(blob=name, ports=ports, pci_ids=["test"], min_graph_version="1.0")
            )
        self.single, self.double = graphs
        self.target = dict(
            provider_options=dict(self.single, batch_graphs={"2": self.double}),
            resident_mib={"cpu:0": 2},
            batch={"example": 2},
        )

    def bind(self, target):
        return bind_package(self.queue, target, self.release)

    def test_budget_includes_every_width(self):
        self.bind(
            dict(
                self.target,
                resident_mib={"cpu:0": 1},
                provider_options=self.single,
                batch={},
            )
        )
        self.assertEqual(self.bind(dict(self.target, resident_mib={"cpu:0": 1}))[-1], {"2": {"cpu:0": 1}})
        with self.assertRaisesRegex(ValueError, "resident host bytes"):
            self.bind(dict(self.target, resident_mib={"cpu:0": 0}))
        _, _, options, equals, _ = self.bind(self.target)
        self.assertEqual(options["batch_graphs"]["2"]["blob"], "@release/w2.blob")
        self.assertEqual(equals["/tensors/x/shape"], [1, 3])

    def test_width_grant_checks_base_and_wide_storage_independently(self):
        target = dict(self.target, resident_mib={"cpu:0": 1}, batch_resident_mib={"2": {"cpu:0": 1}})
        options = self.bind(target)[2]
        self.assertEqual(options["deferred_graph_bytes"], 600 * 1024 + 7)
        with self.assertRaisesRegex(ValueError, "each NPU batch graph"):
            self.bind(dict(target, batch_resident_mib={"3": {"cpu:0": 1}}))
        with self.assertRaisesRegex(ValueError, "positive host resident grant"):
            self.bind(dict(target, batch_resident_mib={"2": {"cpu:0": 0}}))

    def test_output_and_input_contracts(self):
        for name, attr, invalid in [
            ("y", "dtype", "int8"),
            ("x", "direction", "output"),
            ("y", "shape", [2, 3]),
            ("x", "shape", [1, 3]),
        ]:
            with self.subTest(name=name, attr=attr):
                target = deepcopy(self.target)
                target["provider_options"]["batch_graphs"]["2"]["ports"][name][attr] = (
                    invalid
                )
                with self.assertRaisesRegex(ValueError, "incompatible ports"):
                    self.bind(target)

    def test_missing_graph_and_unsupported_step(self):
        with self.assertRaisesRegex(ValueError, "each dispatch width"):
            self.bind(dict(self.target, batch={"example": 3}))
        with self.assertRaisesRegex(ValueError, "no batched session steps"):
            self.bind(dict(self.target, step_batch={"example": 2}))


if __name__ == "__main__":
    unittest.main()
