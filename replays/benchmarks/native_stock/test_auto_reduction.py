"""Automatic plugin selection must still pin the resolved policy."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from check_auto_reduction import BF16, RESULT, receipt, read
from staggered_panel import reduction_receipt


class AutomaticReduction(unittest.TestCase):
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
