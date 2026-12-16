"""Automatic plugin selection must still pin the resolved policy."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from check_auto_reduction import BF16, RESULT, receipt, read
from staggered_panel import reduction_receipt


class AutomaticReduction(unittest.TestCase):
    def test_paged_plan_receipt(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root/"package"
            package.mkdir()
            (package/"plugin.json").write_text(json.dumps(dict(kv_dtype="BF16", paged_logits_dtype="BF16")))
            options = dict(paged_accumulation="FP32", paged_kv_dtype="BF16", paged_kv_bytes=128,
                           paged_logits_dtype="BF16")
            manifest = dict(targets=dict(cuda=dict(worker_options=options)))
            (package/"muxrt_model.json").write_text(json.dumps(manifest))
            result = reduction_receipt(root, dict(options=options))
            for key, value in options.items():
                self.assertEqual(result[key], value)
                with self.assertRaises(ValueError):
                    reduction_receipt(root, dict(options=dict(options, **{key: None})))

            (package/"plugin.json").write_text(json.dumps(dict(paged_logits_dtype="FP32")))
            with self.assertRaisesRegex(ValueError, "logits precision"):
                reduction_receipt(root, dict(options=options))

    def test_paged_activations_require_agreement(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root/"package"
            package.mkdir()
            options = dict(paged_activation_dtype="BF16")
            manifest = dict(targets=dict(cuda=dict(worker_options=options)))
            (package/"muxrt_model.json").write_text(json.dumps(manifest))
            (package/"plugin.json").write_text(json.dumps(options))
            self.assertEqual(reduction_receipt(root, dict(options=options))["paged_activation_dtype"], "BF16")
            with self.assertRaisesRegex(ValueError, "paged attention"):
                reduction_receipt(root, dict(options={}))
            (package/"plugin.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "activation precision"):
                reduction_receipt(root, dict(options=options))

    def test_package_and_plan_must_agree(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root/"package"
            package.mkdir()
            (package/"plugin.json").write_text(json.dumps(dict(bf16_reduction="auto")))
            for options in ({}, {"bf16_reduction": "full"}):
                model = dict(targets=dict(cuda=dict(worker_options=options)))
                (package/"muxrt_model.json").write_text(json.dumps(model))
                self.assertEqual(reduction_receipt(root, dict(options=options))["bf16_reduction"],
                                 options.get("bf16_reduction"))
                with self.assertRaises(ValueError):
                    reduction_receipt(root, dict(options={} if options else {"bf16_reduction": "full"}))

    def test_projection_bytes_are_bound_to_selected_profile(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root/"package"
            package.mkdir()
            (package/"plugin.json").write_text(json.dumps(dict(bf16_reduction="auto")))
            opts = dict(bf16_reduction="full", bf16_projection_bytes=300)
            targets = [dict(profile="resident", worker_options=dict(bf16_reduction="full")),
                       dict(profile="single-copy", worker_options=opts)]
            (package/"muxrt_model.json").write_text(json.dumps(dict(targets=dict(cuda=targets))))
            plan = dict(profile="single-copy", options=opts)
            self.assertEqual(reduction_receipt(root, plan)["profile"], "single-copy")
            for name in ("unknown", "resident"):
                with self.assertRaises(ValueError):
                    reduction_receipt(root, dict(plan, profile=name))

    def test_post_norm_is_bound_to_inspection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root/"package"
            package.mkdir()
            descriptor = package/"plugin.json"
            descriptor.write_text(json.dumps(dict(bf16_reduction="auto")))
            opts = dict(bf16_reduction="full", bf16_post_norm="striped")
            model = dict(targets=dict(cuda=dict(worker_options=opts)))
            (package/"muxrt_model.json").write_text(json.dumps(model))
            self.assertEqual(reduction_receipt(root, dict(options=opts))["bf16_post_norm"], "striped")
            for wrong in [dict(bf16_reduction="full"), dict(opts, bf16_post_norm="grouped")]:
                with self.assertRaises(ValueError):
                    reduction_receipt(root, dict(options=wrong))
            descriptor.write_text(json.dumps(dict(bf16_reduction="auto", bf16_post_norm="grouped")))
            with self.assertRaises(ValueError):
                reduction_receipt(root, dict(options=opts))

    def test_no_policy_loss(self):
        run = read(RESULT, "bf16-serial")
        run["bf16_reduction"] = None
        with patch("check_auto_reduction.read", side_effect=[read(BF16, "bf16-serial"), run]):
            with self.assertRaises(ValueError):
                receipt("bf16", "serial")

    def test_no_output_drift(self):
        run = read(RESULT, "bf16-serial")
        run["trials"][0][0]["tokens"][-1] += 1
        with patch("check_auto_reduction.read", side_effect=[read(BF16, "bf16-serial"), run]):
            with self.assertRaises(ValueError):
                receipt("bf16", "serial")
