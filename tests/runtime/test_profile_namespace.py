"""A profile probe can identify a helper in a split namespace without importing it."""

from hashlib import sha256
import importlib
from pathlib import Path
import py_compile
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime.python_identity import adapter_sources


class ProfileNamespace(unittest.TestCase):
    def test_shared_initializer_is_fingerprinted_once_per_probe(self):
        import os
        from runtime import python_identity

        with TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "probe_shared"
            pkg.mkdir()
            init = pkg / "__init__.py"
            init.write_text("raise AssertionError('initializer executed')\n")
            for name in ("forward", "cache"):
                (pkg / (name + ".py")).write_text("WIDTH = 4\n")
            env = {"MUXRT_PROFILE_MODULES": '["probe_shared.forward","probe_shared.cache"]',
                   "MUXRT_PROFILE_ADAPTERS": "[]"}
            with patch.dict(os.environ, env), patch.object(sys, "argv", ["probe", "--abi-worker"]), \
                    patch.object(sys, "path", [tmp, *sys.path]), \
                    patch.object(python_identity, "source_fingerprint", wraps=python_identity.source_fingerprint) as fingerprint:
                def probe():
                    fingerprint.reset_mock()
                    rows = python_identity.identity()["python_modules"]
                    origins = [call.args[0].origin for call in fingerprint.call_args_list]
                    self.assertCountEqual(origins, map(str, (init, pkg / "forward.py", pkg / "cache.py")))
                    self.assertEqual(rows["probe_shared.forward"][0], rows["probe_shared.cache"][0])
                    return rows["probe_shared.forward"][0]

                first = probe()
                init.write_text("raise AssertionError('updated initializer executed')\n")
                self.assertNotEqual(first, probe())
            self.assertNotIn("probe_shared", sys.modules)

    def test_old_worker_catalog_identifies_current_binding_contract(self):
        import json
        import os
        import subprocess

        script = Path(__file__).resolve().parents[2] / "src/platform/python/runtime/python_identity.py"
        env = dict(os.environ, MUXRT_PROFILE_MODULES='["runtime.release_modules"]', MUXRT_PROFILE_ADAPTERS="[]")
        result = json.loads(subprocess.check_output([sys.executable, str(script), "--abi-worker"], env=env))
        contract = script.with_name("plugin_contract.py")
        self.assertEqual(result["python_modules"]["runtime.plugin_contract"][-1][:2],
                         [str(contract), sha256(contract.read_bytes()).hexdigest()])

    def test_decoder_facades_identify_their_resident_implementations(self):
        import json
        import os
        import subprocess

        script = Path(__file__).resolve().parents[2] / "src/platform/python/runtime/python_identity.py"
        for facade in ("runtime.speculation", "runtime.linear_speculation"):
            env = dict(os.environ, MUXRT_PROFILE_MODULES=json.dumps([facade]), MUXRT_PROFILE_ADAPTERS="[]")
            result = json.loads(subprocess.check_output([sys.executable, script, "--abi-worker"], env=env))
            names = {facade, "plugins.llm.decoding.verification", "runtime.cooperation"}
            if facade == "runtime.linear_speculation":
                names.add("plugins.llm.decoding.linear")
            self.assertEqual(set(result["python_modules"]), names)

    def test_cache_and_lookup_facades_keep_the_implementation_in_the_profile(self):
        import json
        import os
        import subprocess

        script = Path(__file__).resolve().parents[2] / "src/platform/python/runtime/python_identity.py"
        modules = ["runtime.kv_pages", "runtime.continuations", "plugins.llm.decoding.prompt_lookup"]
        env = dict(os.environ, MUXRT_PROFILE_MODULES=json.dumps(modules), MUXRT_PROFILE_ADAPTERS="[]")
        result = json.loads(subprocess.check_output([sys.executable, script, "--abi-worker"], env=env))
        self.assertTrue(set(modules + ["plugins.devices.cuda.kv_pages", "plugins.llm.decoding.continuations",
                                       "plugins.llm.decoding.linear"]).issubset(result["python_modules"]))

    def test_session_driver_identifies_the_execution_modules_in_older_catalogs(self):
        import json
        import os
        import subprocess

        script = Path(__file__).resolve().parents[2] / "src/platform/python/runtime/python_identity.py"
        env = dict(os.environ, MUXRT_PROFILE_MODULES='["runtime.task_worker"]', MUXRT_PROFILE_ADAPTERS="[]")
        result = json.loads(subprocess.check_output([sys.executable, str(script), "--abi-worker"], env=env))
        for name in ("worker_sessions", "forward", "cooperation", "activation", "worker_memory", "worker_frames", "plugin_contract"):
            source = script.with_name(name + ".py")
            self.assertEqual(result["python_modules"]["runtime." + name][-1][:2],
                             [str(source), sha256(source.read_bytes()).hexdigest()])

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

    def test_archive_members_and_selected_bytecode_without_package_imports(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "operators.zip"
            source = root / "operation.py"
            bytecode = root / "operation.pyc"

            def bundle(code, unrelated):
                source.write_text(code)
                py_compile.compile(str(source), cfile=str(bytecode), dfile="op.py", doraise=True,
                                   invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH)
                with ZipFile(archive, "w", compression=ZIP_DEFLATED) as stream:
                    stream.writestr("site_ops/__init__.py", "raise AssertionError('unexpected import')")
                    stream.writestr("site_ops/sibling.py", unrelated)
                    stream.write(bytecode, "site_ops/operation.pyc")
                importlib.invalidate_caches()

            with patch.object(sys, "path", [str(archive), *sys.path]):
                bundle("SIZE = 1", "unused = 0")
                first = adapter_sources("site_ops.operation")
                self.assertIsNotNone(first)
                self.assertEqual([Path(row[0]).name for row in first], ["__init__.py", "operation.pyc"])
                bundle("SIZE = 1", "unused = 2")
                self.assertEqual(adapter_sources("site_ops.operation"), first)
                bundle("SIZE = 2", "unused = 2")
                self.assertNotEqual(adapter_sources("site_ops.operation"), first)
                self.assertIsNone(adapter_sources("site_ops.missing"))
            self.assertNotIn("site_ops", sys.modules)
