"""A native plugin that crashes or rejects input must not take the platform down.

The service runs a Python worker that calls tvm-ffi libraries from the release. A segfault
inside the plugin ends that worker only; the service reports the failure for the request in
flight, keeps accepting requests, and starts a fresh worker for the next one. An exception
inside the plugin is a normal error reply and the same worker keeps serving.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
import unittest

from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import serve

sys.path.insert(0, str(ROOT / "src/products/muxrt/tools"))
import build_native_plugin
from tests.harness import binaries

FIXTURES = ROOT / "tests/fixtures"
PYTHON = sys.executable


def numpy_available():
    try:
        import numpy, tvm_ffi  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipUnless(numpy_available(), "needs numpy and tvm_ffi")
@unittest.skipUnless((binaries.muxrt()).exists(), "needs the release muxrt binary")
class NativeWorkerRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        work = Path(cls.temp.name)
        package = work / "package"
        (package / "native").mkdir(parents=True)
        shutil.copyfile(FIXTURES / "native_worker/worker.py", package / "worker.py")
        for source, name in (("scale.cc", "scale.so"), ("crash.cc", "crash.so")):
            build_native_plugin.build(FIXTURES / "tvm_ffi_stage" / source, package / "native" / name)
        contract = dict(name="native-op", version=1)
        providers = {name: dict(offers=contract, devices=["cpu"]) for name in ("scale", "boom", "reject")}
        stages = {"ops": {name: dict(provider=name, requires=contract) for name in providers}}
        entries = {
            "scale": {"source": "tvm_ffi", "entrypoint": "native/scale.so:scale"},
            "boom": {"source": "tvm_ffi", "entrypoint": "native/crash.so:boom_segv"},
            "reject": {"source": "tvm_ffi", "entrypoint": "native/crash.so:boom_exc"},
        }
        target = dict(python_worker="worker.py", stage_entrypoints=entries,
                      stage_composition=dict(stages=stages, providers=providers),
                      resident_mib={"cpu:0": 64}, work_mib={}, session_mib={})
        spec = dict(abi=1, model="native", tasks=["apply", "crash", "reject"],
                    files=["worker.py", "native/scale.so", "native/crash.so"], targets={"linux-host": target})
        (package / "muxrt_model.json").write_text(json.dumps(spec))
        cls.env = dict(os.environ, MUXRT_CACHE=str(work / "cache"),
                       PATH=f"{Path(PYTHON).parent}:{os.environ['PATH']}")
        raw = subprocess.check_output([PYTHON, ROOT / "src/products/muxrt/tools/catalog.py", package, "--device", "cpu:0",
                                       "--disable-device-plugin", "cuda", "--disable-device-plugin", "intel-npu",
                                       "--python", PYTHON], env=cls.env)
        cls.catalog = json.loads(raw)
        cls.plan = cls.catalog["plans"][0]["id"]
        cls.work = work

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def request(self, sock, task, value, name):
        return call(sock, dict(id=name, task=task, plan=self.plan, input=value))

    def recovered(self, sock, value, name, within=15.0):
        """Retry through the platform's restart backoff until the fresh worker answers.

        A refusal during backoff must say so explicitly; any other error is a real failure.
        """
        deadline = time.monotonic() + within
        refusals = 0
        while True:
            reply = self.request(sock, "apply", value, f"{name}-{refusals}")
            if "ok" in reply:
                return reply, refusals
            self.assertIn("restart backoff", reply.get("error", ""), reply)
            refusals += 1
            self.assertLess(time.monotonic(), deadline, "the service never restarted the worker")
            time.sleep(0.1)

    def test_a_crash_ends_one_request_and_the_service_restarts_the_worker(self):
        with serve(self.work, self.catalog, self.env) as sock:
            self.assertEqual(self.request(sock, "apply", 4.0, "before").get("ok"), 8.0)
            crashed = self.request(sock, "crash", 0.0, "crash")
            self.assertEqual(crashed.get("error_kind"), "worker_failure", crashed)
            self.assertNotIn("ok", crashed)
            reply, _ = self.recovered(sock, 5.0, "after")
            self.assertEqual(reply["ok"], 10.0)
            self.assertEqual(self.request(sock, "apply", 6.0, "again").get("ok"), 12.0)

    def test_repeated_crashes_do_not_wedge_the_service(self):
        with serve(self.work, self.catalog, self.env) as sock:
            for round_number in range(3):
                self.assertEqual(self.request(sock, "crash", 0.0, f"crash{round_number}").get("error_kind"),
                                 "worker_failure")
                reply, _ = self.recovered(sock, float(round_number), f"ok{round_number}")
                self.assertEqual(reply["ok"], 2.0 * round_number)

    def test_a_plugin_exception_is_an_error_reply_and_the_worker_survives(self):
        with serve(self.work, self.catalog, self.env) as sock:
            first = self.request(sock, "apply", 1.0, "one")
            rejected = self.request(sock, "reject", 0.0, "reject")
            self.assertIn("error", rejected, rejected)
            self.assertIn("plugin rejected input", json.dumps(rejected))
            self.assertEqual(self.request(sock, "apply", 2.0, "two").get("ok"), 4.0)
            self.assertEqual(first.get("ok"), 2.0)


if __name__ == "__main__":
    unittest.main()
