import unittest
from hashlib import sha256
import json
import tarfile
from tempfile import TemporaryDirectory

from pathlib import Path
from unittest.mock import patch

from check_bf16_release import check_release, qualify, retain_answers, inventory, verify_installed, check_calibration
from client_burst import verify_checkpoint
from vllm_runtime import bf16_kv_bytes


def sample():
    return [dict(model="a", reference=ref, order=order, version="1", device="gpu",
                 worker="w", schedule="s", gains=[12,18,14], correct=[1,1], peaks=[128,96], lost=[],
                 required_ids=["a"], solved_ids=["a"], native_tokens=[[5, 3], [1, 0]],
                 windows=[(10*i,10*i+2), (10*i+3,10*i+5)])
            for i,(ref,order) in enumerate((ref,order) for ref in ("sglang","vllm")
                                            for order in ("bf16","bf16-reverse"))]


class Installed(unittest.TestCase):
    def test_checkpoint_requires_complete_matching_weights(self):
        files = {"config.json": "arch", "model.safetensors": "weights", "tokenizer.json": "tokenizer"}
        release = {k: {"sha256": v} for k, v in files.items()}
        verify_checkpoint(files, release)
        for key in ("model.safetensors", "config.json", "other.safetensors"):
            with self.assertRaises(ValueError):
                verify_checkpoint(files, dict(release, **{key: {"sha256": "other"}}))
        with self.assertRaises(ValueError):
            verify_checkpoint({"config.json": "arch"}, {"config.json": release["config.json"]})

    def test_archive_calibration_is_bound_to_training_panel(self):
        from profile_layouts import PREPARE_SEED
        row = dict(host_sha256="host", worker="worker")
        context = dict(seed=PREPARE_SEED, schedule="jobs", budget_mib=64, host_sha256="host",
                       worker_sha256="worker", profile_sha256=sha256(b"profile").hexdigest())
        def check(receipt, seed=123):
            check_calibration(receipt, row, b"profile", 64, seed, "jobs")
        check(dict(replay=context))
        with self.assertRaises(ValueError):
            check(dict(replay=context), PREPARE_SEED)
        for k in context:
            with self.subTest(k=k), self.assertRaises(ValueError):
                check(dict(replay=dict(context, **{k: None})))
        with self.assertRaises(ValueError):
            check({})

    def test_frozen_holdout(self):
        from check_bf16_release import verify_frozen
        from profile_layouts import schedule_digest
        panel = [[([1, 2], 64)]]
        fields = ("profile", "layout", "layout_timing", "resident_mib", "native_limit_mib",
                  "host_sha256", "worker", "loaded", "files", "gpu", "descriptor")
        old = dict.fromkeys(fields, "a")
        old.update(seed=1, schedule=schedule_digest(panel))
        def check(new, prompts, cal=1):
            with patch("check_bf16_release.read", side_effect=[1, cal, old, new]), \
                 patch("profile_layouts.sequence_groups", return_value=(panel, [])):
                verify_frozen(None, None, None, None, prompts)
        fresh = [[([2, 1], 64)]]
        check(old, fresh)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            check(old, panel)
        with self.assertRaisesRegex(ValueError, "calibration changed"):
            check(old, fresh, 2)
        for field in fields:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "deployment changed"):
                check(dict(old, **{field: "b"}), fresh)

    def test_archive_binding(self):
        profile = b'{"model_type":"fixture"}'
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"muxrt-test-linux-x86_64"
            plugin = root/"plugins/fixture"
            plugin.mkdir(parents=True)
            (root/"bin").mkdir()
            (root/"bin/muxrt").write_bytes(b"host")
            (plugin/"plugin.json").write_bytes(profile)
            (plugin/"worker").write_bytes(b"native")
            path = root.with_suffix(".tar.gz")
            with tarfile.open(path, "w:gz") as bundle:
                bundle.add(root, arcname=root.name)
            release = inventory(path)
            self.assertEqual(release["archive_sha256"], sha256(path.read_bytes()).hexdigest())
        config = dict(num_key_value_heads=4, num_attention_heads=8, num_hidden_layers=2, hidden_size=16)
        loaded = dict(weights="BF16", kv_dtype="BF16", page_tokens=16, kv_bytes=bf16_kv_bytes(config, 4))
        run = dict(version="MuxRT test", host_sha256=sha256(b"host").hexdigest(),
                   worker=sha256(b"native").hexdigest(), descriptor=dict(json.loads(profile), max_sessions=4),
                   calibrated=False, loaded=loaded)
        verify_installed(run, release, profile, config)
        verify_installed(dict(run, calibrated=True), release, profile, config, calibrated=True)
        with self.assertRaisesRegex(ValueError, "calibration mode"):
            verify_installed(run, release, profile, config, calibrated=True)
        for bad in (dict(calibrated=True), dict(host_sha256="old"), dict(version="MuxRT old"), dict(worker="other"),
                    dict(descriptor=dict(run["descriptor"], max_sessions=2)), dict(loaded=None),
                    dict(loaded=dict(loaded, weights="FP16")), dict(loaded=dict(loaded, kv_dtype="FP32")),
                    dict(loaded=dict(loaded, kv_bytes=20)), dict(loaded=dict(loaded, page_tokens=32))):
            with self.assertRaises(ValueError):
                verify_installed(dict(run, **bad), release, profile, config)
        with self.assertRaises(ValueError):
            verify_installed(run, release, b"{}", config)


class Release(unittest.TestCase):
    def test_single_profile_requires_explicit_calibrated_case(self):
        cases = [("a", "profile", "30", "20")]
        with self.assertRaisesRegex(ValueError, "calibrated archive"):
            qualify(Path("."), cases, 12, release={}, single_profile_cases=[["a", "vllm"]])
        for pair in (["b", "vllm"], ["a", "other"]):
            with self.assertRaisesRegex(ValueError, "supplied case"):
                qualify(Path("."), cases, 12, release={}, calibrated=True, single_profile_cases=[pair])

    @patch("builtins.print")
    @patch("check_bf16_release.audit", side_effect=[True, False, True, True])
    @patch("check_bf16_release.compare")
    def test_previous_loss_cannot_be_erased(self, compare, audit, _):
        def pair(*args, **kwargs):
            ref = "sglang" if kwargs["sglang"] else "vllm"
            kwargs["observations"].extend(r for r in sample() if r["reference"] == ref)
            return True

        compare.side_effect = pair
        history = [("a", "sglang", "old", "10"), ("a", "vllm", "older", "11")]
        self.assertFalse(qualify(Path("."), [("a", "profile", "30", "20")], 12, history))
        self.assertEqual([(call.args[0], call.args[4]) for call in audit.call_args_list],
                         [(Path(deployment)/"a", ref) for ref in ("sglang", "vllm")
                          for deployment in ("sglang", "vllm")])

    @patch("builtins.print")
    def test_same_count_different_correct_answers(self, _):
        rows = sample()
        rows[-1].update(required_ids=["b"], solved_ids=["b"])
        self.assertFalse(retain_answers(rows))
        for row in rows:
            row["solved_ids"] = ["a", "b"]
        self.assertTrue(retain_answers(rows))
        self.assertTrue(retain_answers(rows + [dict(sample()[0], model="other")]))

    def test_cross_reference_overlap(self):
        rows = sample()
        rows[2]["windows"][0] = (14,17)
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_release(rows)

    def test_different_worker_or_input(self):
        for key in ("worker", "schedule", "device", "version"):
            rows = sample()
            rows[-1][key] = "other"
            with self.assertRaisesRegex(ValueError, "changed"):
                check_release(rows)

    def test_required_orders(self):
        rows = sample()
        with self.assertRaisesRegex(ValueError, "missing"):
            check_release(rows[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            check_release(rows+rows[:1])

    def test_drift_is_reported_separately(self):
        rows = sample()
        self.assertEqual(check_release(rows), {"a":0})
        rows[-1]["native_tokens"][0][1] = 4
        self.assertEqual(check_release(rows), {"a":1})
