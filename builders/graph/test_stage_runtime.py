"""The builder owns text smoke checks before publishing a runtime receipt."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .stage_runtime import digest, stage


class StageRuntimeTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.folder = root/"deployment"
        (self.folder/"package").mkdir(parents=True)
        graph = dict(nodes=[dict(shape=[64])])
        manifest = dict(targets=dict(cuda=dict(worker_options=dict(graph=graph))))
        (self.folder/"package/muxrt_model.json").write_text(json.dumps(manifest))
        (root/"bin").mkdir()
        for name in ("bin/muxrt-cuda-probe", "LICENSE", "THIRD-PARTY-NOTICES.txt"):
            (root/name).write_text(name)
        self.host = root/"bin/muxrt"

    def install(self, body):
        self.host.write_text('#!/bin/sh\ntest "$1" = generate || exit 1\n'+body)
        self.host.chmod(0o755)
        stage(self.root, self.folder, digest(self.host))

    def test_mismatched_generation_leaves_no_receipt(self):
        with self.assertRaisesRegex(ValueError, "streamed text differs"):
            self.install('if test "$2" = --stream; then echo partial; else echo whole; fi\n')
        self.assertFalse((self.folder/"runtime.json").exists())

    def test_receipt_covers_installed_files(self):
        self.install('echo result\n')
        receipt = json.loads((self.folder/"runtime.json").read_bytes())
        self.assertEqual(receipt["schema"], "decoder-runtime-v1")
        names = ("bin/muxrt", "bin/muxrt-cuda-probe", "LICENSE", "THIRD-PARTY-NOTICES.txt")
        self.assertEqual(receipt["files"], {k: digest(self.root/k) for k in names})
