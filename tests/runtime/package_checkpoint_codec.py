"""Check package snapshot limits and identity before a model can copy or allocate state."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

_REPO = Path(__file__).resolve().parents[2]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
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

    def test_optional_bound_includes_the_actual_header_at_the_current_boundary(self):
        def bound():
            return self.checkpoint.staging_bound("request", self.session)

        self.assertIsNone(bound())
        self.model.checkpoint_payload_bound = self.model.checkpoint_size
        self.assertEqual(bound(), self.export()["bytes"])
        self.session.sequence = 101
        self.session.boundary = {"update": "下一步"}
        self.assertEqual(bound(), self.export()["bytes"])
        self.model.checkpoint_payload_bound = lambda state: 100
        self.assertGreater(bound(), self.export()["bytes"])
        for invalid in (-1, True, None, 0.5):
            self.model.checkpoint_payload_bound = lambda state, value=invalid: value
            self.assertIsNone(bound())

    def test_preflight_checks_header_and_payload(self):
        for allowance in (0, 3):
            with (
                self.subTest(allowance=allowance),
                self.assertRaisesRegex(ValueError, "allowance"),
            ):
                self.export(allowance)
        self.assertEqual(self.model.writes, 0)
        self.assertFalse(list(self.directory.iterdir()))

    def test_named_profiles_require_explicit_compatible_state(self):
        def codec(profile, compatibility=None, revision="r1", schema="raw-v1"):
            model = Codec()
            model.checkpoint_format = schema
            model.checkpoint_compatibility = compatibility
            plan = dict(
                model="example",
                profile=profile,
                id="gpu-" + profile,
                options={"revision": revision},
                tasks=["run"],
            )
            return PackageCheckpoint.for_model(plan, model)

        for group in [None, "portable-v1"]:
            source = codec("a", group)
            source.export("request", self.session, self.directory, 1024)
            for target in [
                codec("b"),
                codec("b", "different"),
                codec("b", group, revision="r2"),
                codec("b", group, schema="raw-v2"),
            ]:
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    target.restore("request", self.directory, 1024)
                self.assertEqual(target.model.reads, 0)
            target = codec("b", group) if group else codec("a")
            self.assertEqual(target.restore("request", self.directory, 1024)[1], b"abc")
        with self.assertRaisesRegex(ValueError, "checkpoint_compatibility"):
            codec("a", "  ")

    def test_cold_and_active_staged_targets_agree_on_checkpoint_ownership(self):
        base = dict(model="example", options={"revision": "r1"}, compute=["lab:0"], tasks=["run"])
        target = dict(base, id="tile", stage_composition={"stages": {"score": {
            "forward": {"provider": "tiled"}, "optional": {"optional": True},
        }}})
        live = dict(base, id="tile", stage_bindings={"score": {"forward": "tiled"}})
        other = dict(base, id="dense", stage_bindings={"score": {"forward": "dense"}})
        for compatibility in (None, "portable"):
            model = Codec()
            model.checkpoint_compatibility = compatibility
            source = PackageCheckpoint.for_model(live, model)
            cold = PackageCheckpoint.codec(target, model.checkpoint_format, compatibility)
            self.assertEqual(cold["snapshot_group"], source.group)
            source.export("request", self.session, self.directory, 1024)
            replica = PackageCheckpoint.for_model(dict(live, id="replica"), model)
            self.assertEqual(replica.group, source.group)
            moved = PackageCheckpoint.for_model(dict(live, compute=["other:0"]), model)
            self.assertEqual(moved.group == source.group, compatibility is not None)
            second = PackageCheckpoint.for_model(other, model)
            if compatibility is None:
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    second.restore("request", self.directory, 1024)
                self.assertEqual(model.reads, 0)
            else:
                self.assertEqual(second.restore("request", self.directory, 1024)[1], b"abc")

        opaque = PackageCheckpoint.codec(base, "raw-v1")
        for plan in (dict(base, stage_bindings={}), dict(base, stage_composition={
            "stages": {"score": {"optional": {"optional": True}}}})):
            self.assertEqual(PackageCheckpoint.codec(plan, "raw-v1"), opaque)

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
