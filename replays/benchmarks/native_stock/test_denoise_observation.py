import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from denoise_plan import observe_phase


class DenoiserObservationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.package = Path(tmp.name)
        self.out = self.package/"trace.json"
        self.weights = self.package/"diffusion_pytorch_model.safetensors"
        self.weights.write_bytes(b"checkpoint")
        for name in ("plugin.json", "worker"):
            (self.package/name).write_bytes(name.encode())
        nodes = [dict(id="a", reads=["latent"])]
        self.target = dict(session_mib={"$device": 8}, execution_plan=dict(
            tasks=dict(diffuse=dict(phases=dict(denoise=dict(nodes=nodes))))))
        self.steps = [dict(phase="denoise", resources=dict(operators=[dict(id="a", bytes=64)]))
                      for _ in range(2)]
        self.steps[1]["resources"]["operators"][0]["borrowed_state"] = "latent"

    def measure(self, change=False):
        def reply(*args, **kwargs):
            if change:
                self.weights.write_bytes(b"new checkpoint")
            return json.dumps(dict(ok={}, trace=self.steps))
        with patch("denoise_plan.subprocess.check_output", side_effect=reply):
            observe_phase([], {}, {}, self.package, self.target, self.out)

    def test_bind_trace_and_keep_existing_report(self):
        self.measure()
        report = json.loads(self.out.read_bytes())
        self.assertEqual(report["weights_sha256"], hashlib.sha256(b"checkpoint").hexdigest())
        self.assertEqual(report["continuation_outputs"][0]["borrowed_state"], "latent")
        with self.assertRaises(FileExistsError):
            self.measure()

    def test_reject_mutation_and_invalid_continuation(self):
        with self.assertRaisesRegex(ValueError, "changed during measurement"):
            self.measure(change=True)
        self.steps[1]["resources"]["operators"][0]["borrowed_state"] = "other"
        with self.assertRaisesRegex(ValueError, "invalid borrowed"):
            self.measure()
        self.assertFalse(self.out.exists())
