"""Check that concurrent package hashing preserves the release identity."""
import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

_REPO = Path(__file__).resolve().parents[2]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime.model_package import artifacts


class PackageArtifactsTest(unittest.TestCase):
    def test_shards_and_small_files_use_the_content_identity(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            declaration = "muxrt_model.json"
            source = b'{"abi":1}'
            names = ["a.bin", "b.bin", "runner.py"]
            for name, byte, size in zip(names, [b"a", b"b", b"c"], [8 << 20, 9 << 20, 1]):
                (folder / name).write_bytes(byte * size)
            objects, revision = artifacts(folder, declaration, names, source)
            hashes = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in names}
            hashes[declaration] = hashlib.sha256(source).hexdigest()
            self.assertEqual({k: v["sha256"] for k, v in objects.items()}, hashes)
            expected = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode())
            self.assertEqual(revision, expected.hexdigest())
            with (folder / "b.bin").open("r+b") as changed:
                changed.write(b"x")
            self.assertNotEqual(artifacts(folder, declaration, names, source)[1], revision)
            with self.assertRaisesRegex(ValueError, "invalid package file"):
                artifacts(folder, declaration, names + ["a.bin"], source)


if __name__ == "__main__":
    unittest.main()
