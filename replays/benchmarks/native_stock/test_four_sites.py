"""Cache replacement must be isolated, shape-specific and complete."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from four_sites import choices, prepare


class SitesTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.reference = self.root/"cache-control"
        self.base = self.root/"cache-restricted"
        for path, tactic in ((self.reference, 19), (self.base, 24)):
            entries = path/"entries"
            entries.mkdir(parents=True)
            for k in (1280, 2048, 4864):
                shapes = [{"__tuple__": [768, k]}, {"__tuple__": [k, 2560]}]
                key = {"__tuple__": [None, None, {"__tuple__": shapes}]}
                data = dict(runner="CutlassFp4GemmRunner", tactic=tactic, key_fields=key)
                (entries/f"{k}.json").write_text(json.dumps(data))

    def test_private_replacement(self):
        dest = self.root/"private"
        self.assertEqual(prepare(self.root, dest, "down"), [[768, 4864, 2560, 24, 19]])
        self.assertEqual(choices(dest)[768, 4864, 2560][1], 19)
        self.assertEqual(choices(dest)[768, 2048, 2560][1], 24)
        self.assertEqual(choices(self.base)[768, 4864, 2560][1], 24)
        with self.assertRaises(FileExistsError):
            prepare(self.root, dest, "attention")

    def test_reject_partial_cache(self):
        (self.reference/"entries/4864.json").unlink()
        with self.assertRaisesRegex(ValueError, "different projection"):
            prepare(self.root, self.root/"private", "both")
