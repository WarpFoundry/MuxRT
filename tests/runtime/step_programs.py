"""Target-specific step programs: declaration validation, load-time admission and fallback."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime import state_spec, step_programs
from runtime.step_programs import ProgramGrant, StepProgram

SPEC = {"groups": [{"kind": "paged_kv", "layers": 32, "page_tokens": 16,
                    "bytes_per_token": 4096, "dtype": "bfloat16", "format": "paged"}]}
BLOB = b"precompiled decode step"


def _decl(**over):
    base = {"name": "decode", "file": "decode.bin",
            "digest": "sha256:" + hashlib.sha256(BLOB).hexdigest(),
            "state_spec_digest": "a" * 64, "weight_layout": "dense", "yield": "layer",
            "mib": 512, "buckets": [{"width": 8, "worst_step_us": 2400},
                                    {"width": 1, "worst_step_us": 900}]}
    base.update(over)
    return base


class DeclarationTest(unittest.TestCase):
    def test_round_trip_sorts_buckets(self):
        program = StepProgram.from_dict(_decl())
        self.assertEqual([b.width for b in program.buckets], [1, 8])
        self.assertEqual(StepProgram.from_dict(program.as_dict()), program)

    def test_malformed_declarations_are_errors(self):
        drop = {k: v for k, v in _decl().items() if k != "mib"}
        bad = [(_decl(extra=1), "unknown"), (drop, "missing"), (_decl(name="Decode"), "name"),
               (_decl(file="../x.bin"), "file"), (_decl(file="sub/x.bin"), "file"),
               (_decl(digest="md5:00"), "digest"), (_decl(state_spec_digest="xyz"), "state_spec"),
               (_decl(weight_layout=""), "weight_layout"), (_decl(**{"yield": "token"}), "yield"),
               (_decl(mib=-1), "mib"), (_decl(mib=True), "mib"), (_decl(buckets=[]), "no buckets"),
               (_decl(buckets=[{"width": 0, "worst_step_us": 1}]), "positive"),
               (_decl(buckets=[{"width": 2}]), "worst_step_us"),
               (_decl(buckets=[{"width": 2, "worst_step_us": 1}] * 2), "repeats"),
               ([], "object")]
        for data, needle in bad:
            with self.subTest(needle=needle), self.assertRaisesRegex(ValueError, needle):
                StepProgram.from_dict(data)

    def test_grant_and_target_are_validated(self):
        with self.assertRaisesRegex(ValueError, "grant yield"):
            ProgramGrant(yield_granularity="token")
        with self.assertRaisesRegex(ValueError, "target"):
            step_programs.choose("../cuda", [], None, "dense", ProgramGrant())


class LoadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.folder = self.root / "programs" / "cuda"
        self.folder.mkdir(parents=True)
        self.state = state_spec.digest(SPEC)

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name, blob=BLOB, **over):
        decl = _decl(name=name, file=f"{name}.bin", state_spec_digest=self.state, **over)
        (self.folder / f"{name}.bin").write_bytes(blob)
        (self.folder / f"{name}.json").write_text(json.dumps(decl))

    def _choose(self, grant=ProgramGrant(), layout="dense", state=None):
        return step_programs.choose("cuda", step_programs.load(self.root, "cuda"),
                                    self.state if state is None else state, layout, grant)

    def test_matching_program_is_chosen_and_named_in_receipt(self):
        self._write("decode")
        choice = self._choose(ProgramGrant(mib=1024, max_step_us=1000, yield_granularity="layer"))
        self.assertTrue(choice.chosen)
        self.assertEqual([b.width for b in choice.buckets], [1])  # width 8 is over latency
        self.assertEqual(choice.select(1).width, 1)
        self.assertIsNone(choice.select(4))
        receipt = choice.receipt()
        self.assertEqual(receipt["program"], "decode")
        self.assertIsNone(receipt["fallback_reason"])
        self.assertEqual((receipt["program_hits"], receipt["program_misses"]), (1, 1))

    def test_each_mismatch_falls_back_with_its_reason(self):
        cases = [({"blob": b"tampered"}, {}, "file digest"),
                 ({}, {"state": "b" * 64}, "state spec"),
                 ({}, {"layout": "awq-packed"}, "weight layout"),
                 ({}, {"grant": ProgramGrant(mib=256)}, "MiB"),
                 ({}, {"grant": ProgramGrant(max_step_us=500)}, "over grant"),
                 ({"yield": "step"}, {"grant": ProgramGrant(yield_granularity="layer")}, "yields")]
        for write, call, needle in cases:
            with self.subTest(needle=needle):
                for path in self.folder.iterdir():
                    path.unlink()
                write = dict(write)
                blob = write.pop("blob", BLOB)
                self._write("decode", blob=blob, **{k: v for k, v in write.items()})
                choice = self._choose(**call)
                self.assertFalse(choice.chosen)
                self.assertIsNone(choice.select(1))
                receipt = choice.receipt()
                self.assertIsNone(receipt["program"])
                self.assertIn(needle, receipt["fallback_reason"])
                self.assertIn("decode", receipt["rejected"])

    def test_missing_file_and_undeclared_state_fall_back(self):
        self._write("decode")
        (self.folder / "decode.bin").unlink()
        self.assertIn("missing", self._choose().fallback_reason)
        self._write("decode")
        choice = step_programs.choose("cuda", step_programs.load(self.root, "cuda"), None,
                                      "dense", ProgramGrant())
        self.assertIn("no state spec", choice.fallback_reason)

    def test_first_acceptable_program_in_name_order_wins(self):
        self._write("a-big", mib=4096)
        self._write("b-small", mib=128)
        self._write("c-other", mib=64)
        choice = self._choose(ProgramGrant(mib=1024))
        self.assertEqual(choice.program.name, "b-small")
        self.assertIn("a-big", choice.receipt()["rejected"])

    def test_absent_target_and_bad_json_on_disk(self):
        choice = step_programs.choose("cuda", step_programs.load(self.root, "npu"),
                                      self.state, "dense", ProgramGrant())
        self.assertEqual(choice.fallback_reason, "no programs for target cuda")
        (self.folder / "broken.json").write_text(json.dumps({"name": "broken"}))
        with self.assertRaisesRegex(ValueError, "missing"):
            step_programs.load(self.root, "cuda")

    def test_grant_is_not_changed_by_choice(self):
        self._write("decode")
        grant = ProgramGrant(mib=1024, max_step_us=5000, yield_granularity="layer")
        self._choose(grant)
        self.assertEqual(grant, ProgramGrant(1024, 5000, "layer"))


class NoTorchTest(unittest.TestCase):
    def test_imports_without_torch(self):
        code = ("import sys; sys.modules['torch'] = None; "
                f"sys.path[:0] = [{str(_REPO / 'src/platform/python')!r}]; "
                "import runtime.step_programs")
        subprocess.run([sys.executable, "-c", code], check=True)


if __name__ == "__main__":
    unittest.main()
