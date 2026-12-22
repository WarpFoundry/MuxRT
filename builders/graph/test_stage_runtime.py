"""The builder owns text smoke checks before publishing a runtime receipt."""
import json
import shutil
import subprocess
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

    def test_preview_receipt_includes_text_and_source_metadata(self):
        names = ("sources.json", "text.json", "deploy.json")
        for name in names:
            (self.folder/name).write_text(name)
        self.install('echo result\n')
        files = json.loads((self.folder/"runtime.json").read_bytes())["files"]
        for name in names:
            self.assertEqual(files[name], digest(self.folder/name))

    @unittest.skipUnless(shutil.which("jq"), "bundle smoke check requires jq")
    def test_smoke_checks_preview_sources_before_generation(self):
        folder = self.folder
        smoke = Path(__file__).resolve().parents[2]/".github/scripts/smoke-decoder-bundle.sh"
        for name in ("deploy.json", "tokenizer.json", "package/weights.bin", "package/worker"):
            (folder/name).write_text(name)
        plan = dict(graph_sha256="a"*64, weights_sha256=digest(folder/"package/weights.bin"))
        (folder/"prefix-plan.json").write_text(json.dumps(plan))
        text = dict(manifest_sha256=digest(folder/"package/muxrt_model.json"),
                    tokenizer_sha256=digest(folder/"tokenizer.json"))
        (folder/"text.json").write_text(json.dumps(text))
        self.install('echo result\n')
        names = ("deploy.json", "prefix-plan.json", "package/worker", "package/weights.bin",
                 "package/muxrt_model.json")
        source = dict(schema="decoder-sources-v1", planned_from="onnx",
                      sources=dict(onnx="1"*64, pt2="2"*64), host_sha256=digest(self.host),
                      checked=dict(schema="graph-source-v1", format="pt2", **plan),
                      files={k: digest(folder/k) for k in names})

        def check(expected, **changes):
            (folder/"sources.json").write_text(json.dumps(dict(source, **changes)))
            run = subprocess.run(["sh", smoke, folder], capture_output=True)
            self.assertEqual(run.returncode == 0, expected, run.stderr)

        check(True)
        check(True, planned_from="pt2", checked=dict(source["checked"], format="onnx"))
        check(True, schema="decoder-source-only-v1", sources=dict(pt2="2"*64), planned_from="pt2")
        check(False, planned_from="pt2")
        check(False, sources=dict(onnx="1"*64, pt2="1"*64))
        check(False, checked=dict(source["checked"], graph_sha256="b"*64))
        check(False, schema="decoder-source-only-v1", sources=dict(onnx="1"*64))
        # Bind the same preview as a newly staged runtime and change only the stop IDs.
        runtime = json.loads((folder/"runtime.json").read_bytes())
        check(True)
        for name in ("sources.json", "deploy.json", "text.json"):
            runtime["files"][name] = digest(folder/name)
        (folder/"runtime.json").write_text(json.dumps(runtime))
        check(True)
        (folder/"text.json").write_text(json.dumps(dict(text, eos_token_ids=[3])))
        check(False)
