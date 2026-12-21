import unittest
from hashlib import sha256
import json
import tarfile
from tempfile import TemporaryDirectory

from pathlib import Path
from unittest.mock import patch

from check_bf16_release import check_release, qualify, retain_answers, inventory, verify_installed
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
        for bad in (dict(calibrated=True), dict(host_sha256="old"), dict(version="MuxRT old"), dict(worker="other"),
                    dict(descriptor=dict(run["descriptor"], max_sessions=2)), dict(loaded=None),
                    dict(loaded=dict(loaded, weights="FP16")), dict(loaded=dict(loaded, kv_dtype="FP32")),
                    dict(loaded=dict(loaded, kv_bytes=20)), dict(loaded=dict(loaded, page_tokens=32))):
            with self.assertRaises(ValueError):
                verify_installed(dict(run, **bad), release, profile, config)
        with self.assertRaises(ValueError):
            verify_installed(run, release, b"{}", config)


class Release(unittest.TestCase):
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
