"""Exercise the lazy device boundary in the installed package worker protocol."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


WORKER = Path(__file__).resolve().parents[2] / "src/platform/python/runtime/package_worker.py"


class WorkerMemoryProvider(unittest.TestCase):
    def run_frames(self, frames, **env):
        proc = subprocess.run([sys.executable, WORKER], text=True, capture_output=True,
                              input="".join(json.dumps(frame) + "\n" for frame in frames),
                              env=os.environ | env, check=True)
        return list(map(json.loads, proc.stdout.splitlines()))

    def test_unmanaged_package_never_imports_memory_provider(self):
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.py"
            model.write_text("def load_model(context): return lambda task, data: data\n")
            plan = dict(compute=["site:0"], options=dict(entry=str(model), revision="one"))
            replies = self.run_frames([
                dict(op="load", plan=plan),
                dict(op="infer", request=dict(id="one", task="echo", input=[1, 2])),
                dict(op="profile_memory", domain="site:0", reset=True),
                dict(op="infer", request=dict(id="two", task="echo", input=[3])),
            ], MUXRT_WORKER_MEMORY_PROVIDER="absent_site_memory")
            self.assertTrue(replies[0]["stateless_infer"])
            self.assertEqual(replies[1]["ok"]["output"], [1, 2])
            self.assertIn("absent_site_memory", replies[2]["error"])
            self.assertEqual(replies[3]["ok"]["output"], [3])

    def test_model_load_cannot_redirect_later_measurements(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "chosen.py").write_text("def profile_memory(domain, reset): return {'value': 42}\n")
            model = root / "model.py"
            model.write_text(
                "import os\n"
                "def load_model(context):\n"
                "    os.environ['MUXRT_WORKER_MEMORY_PROVIDER'] = 'different_memory'\n"
                "    return lambda task, data: data\n"
            )
            plan = dict(compute=["site:0"], options=dict(entry=str(model), revision="one"))
            loaded, sampled = self.run_frames([
                dict(op="load", plan=plan), dict(op="profile_memory", domain="site:0", reset=True),
            ], MUXRT_WORKER_MEMORY_PROVIDER="chosen", PYTHONPATH=tmp)
            self.assertTrue(loaded["stateless_infer"])
            self.assertEqual(sampled, {"ok": {"value": 42}})

    def test_site_sampler_is_independent_of_the_allocator(self):
        with TemporaryDirectory() as tmp:
            provider = Path(tmp) / "sample_only.py"
            provider.write_text(
                "import sys\n"
                "assert 'torch' not in sys.modules and 'plugins.devices.cuda.device_plugin' not in sys.modules\n"
                "def profile_memory(domain, reset): return dict(domain=domain, reset=reset)\n"
            )
            sample = dict(op="profile_memory", domain="site:1", reset=True)
            measured, failed, measured_again = self.run_frames([
                sample, dict(op="prepare_fixed_pool", domain="site:1", peak_mib=12, outside_pool_mib=4),
                dict(sample, reset=False),
            ], MUXRT_WORKER_MEMORY_PROVIDER="sample_only", PYTHONPATH=tmp)
            self.assertEqual(measured["ok"], dict(domain="site:1", reset=True))
            self.assertIn("prepare_fixed_pool", failed["error"])
            self.assertEqual(measured_again["ok"], dict(domain="site:1", reset=False))
