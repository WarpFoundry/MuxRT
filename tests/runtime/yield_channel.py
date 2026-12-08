"""An activation can distinguish a quiet live dispatcher from an unattached worker."""

import sys
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime import cooperation


class YieldChannel(unittest.TestCase):
    def test_next_attachment_replaces_the_previous_instance(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ):
            hint = Path(tmp) / "hint"
            hint.write_bytes(b"\0")
            try:
                os.environ["MUXRT_WORKER_YIELD_PAGE"] = str(hint)
                cooperation.attach()
                self.assertTrue(cooperation.yield_channel_attached())
                self.assertFalse(cooperation.yield_requested())
                hint.write_bytes(b"\1")
                self.assertTrue(cooperation.yield_requested())
                del os.environ["MUXRT_WORKER_YIELD_PAGE"]
                cooperation.attach()
                self.assertFalse(cooperation.yield_channel_attached())
                self.assertFalse(cooperation.yield_requested())
            finally:
                os.environ.pop("MUXRT_WORKER_YIELD_PAGE", None)
                cooperation.attach()
