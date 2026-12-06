"""A profile probe can identify a helper in a split namespace without importing it."""

from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.runtime.python_identity import adapter_sources


class ProfileNamespace(unittest.TestCase):
    def test_search_only_the_namespace_selected_by_the_parent(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = root / "a", root / "b"
            for part in (first, second):
                (part / "profile_site/drivers").mkdir(parents=True)
            entry = second / "profile_site/drivers/vendor"
            entry.mkdir()
            init = entry / "__init__.py"
            init.write_text("raise AssertionError('imported during a memory probe')\n")
            sampler = entry / "sample.py"
            sampler.write_text("VERSION = 1\n")
            # A top-level module with the same name cannot satisfy this nested dependency.
            (first / "sample.py").write_text("raise AssertionError('unrelated module')\n")
            with patch.object(sys, "path", [str(first), str(second), *sys.path]):
                before = adapter_sources("profile_site.drivers.vendor.sample")
                self.assertEqual([p for p, *_ in before], [str(init), str(sampler)])
                self.assertEqual(before[-1][1], sha256(sampler.read_bytes()).hexdigest())
                sampler.write_text("VERSION = 2\n")
                self.assertNotEqual(before, adapter_sources("profile_site.drivers.vendor.sample"))
                self.assertIsNone(adapter_sources("profile_site.drivers.absent"))
            self.assertNotIn("profile_site.drivers.vendor", sys.modules)
