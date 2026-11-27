"""Check package snapshot limits and identity before a model can copy or allocate state."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins"))
from runtime.session_checkpoint import PackageCheckpoint


class Codec:
    checkpoint_format = "raw-v1"

    def __init__(self):
        self.writes = self.reads = 0

    def checkpoint_size(self, state):
        return 3

    def write_checkpoint(self, state, stream):
        self.writes += 1
        stream.write(state)

    def read_checkpoint(self, task, stream):
        self.reads += 1
        return stream.read()


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.model = Codec()
        plan = {"model": "example", "options": {"revision": "r1"}, "tasks": ["run"]}
        self.checkpoint = PackageCheckpoint.for_model(plan, self.model)
        self.session = SimpleNamespace(
            task="run", sequence=5, boundary={"update": 7}, state=b"abc"
        )

    def export(self, allowance=1024):
        return self.checkpoint.export(
            "request", self.session, self.directory, allowance
        )

    def test_preflight_checks_header_and_payload(self):
        for allowance in (0, 3):
            with (
                self.subTest(allowance=allowance),
                self.assertRaisesRegex(ValueError, "allowance"),
            ):
                self.export(allowance)
        self.assertEqual(self.model.writes, 0)
        self.assertFalse(list(self.directory.iterdir()))

    def test_model_must_write_declared_size(self):
        for data in (b"ab", b"abcd"):
            with (
                self.subTest(data=data),
                self.assertRaisesRegex(ValueError, "declared payload"),
            ):
                self.session.state = data
                self.export()
            self.assertFalse((self.directory / "session.json").exists())

    def test_image_checked_before_model_allocates(self):
        report = self.export()

        def restore(budget):
            return self.checkpoint.restore("request", self.directory, budget)

        with self.assertRaisesRegex(ValueError, "allowance"):
            restore(report["bytes"] - 1)
        header = self.directory / "session.json"
        original = json.loads(header.read_bytes())
        for key, value in [
            ("task", "other"),
            ("id", "other"),
            ("group", "other"),
            ("payload_bytes", 4),
        ]:
            header.write_text(json.dumps(original | {key: value}))
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(ValueError, "incompatible"),
            ):
                restore(1024)
        self.assertEqual(self.model.reads, 0)
        self.export()
        restored = restore(report["bytes"])
        self.assertEqual(restored, ("run", b"abc", 5, {"update": 7}, report))


if __name__ == "__main__":
    unittest.main()
