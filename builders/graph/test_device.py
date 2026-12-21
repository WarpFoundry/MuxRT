"""Deployment policy identity and usage come from the installed helper."""
import json
from pathlib import Path
import subprocess
from unittest import TestCase
from unittest.mock import call, patch

from .device import CudaDevice, hardware


class DeviceTest(TestCase):
    host = Path(__file__)
    queue = "cuda:GPU-ab"
    inventory = {queue: dict(arch="sm_120", driver="595", capacity=16000)}
    props = dict(arch="sm_120", driver="595", vendor="nvidia", device="Example")

    def replies(self, *values):
        return patch("subprocess.check_output", side_effect=[json.dumps(v) for v in values])

    def test_probe_and_usage_pinned_to_one_queue(self):
        with self.replies(self.inventory, self.props, {"73": 11}) as run:
            device = CudaDevice(self.host)
            self.assertEqual(device.hardware, "Example, 595, 12.0")
            self.assertEqual(device.label, "Example, 595")
            self.assertEqual(device.processes(), {73: 11})
        probe = self.host.resolve().with_name("muxrt-cuda-probe")
        self.assertEqual(run.call_args_list, [call([probe, *args], timeout=5) for args in
                                             (["inventory"], ["fingerprint", "GPU-ab"], ["usage", "GPU-ab"])])

    def test_policy_format(self):
        with self.replies({self.queue: dict(self.inventory[self.queue], arch="sm_89")},
                          dict(self.props, arch="sm_89")):
            self.assertEqual(hardware(self.host), "Example, 595, 8.9")

    def test_reject_ambiguous_or_changed_identity(self):
        for rows in ({}, {self.queue: {}, "cuda:GPU-b": {}}, {"cuda:0": {}}, [], {self.queue: None}):
            with self.replies(rows), self.assertRaises(ValueError):
                hardware(self.host)
        for change in (dict(arch="sm_90"), dict(vendor="other"), dict(driver="different"), dict(device="")):
            with self.replies(self.inventory, dict(self.props, **change)), self.assertRaises(ValueError):
                hardware(self.host)

    def test_bad_process_samples(self):
        for sample in ({"0": 4}, {"1": -1}, {"12": True}, {"-1": 0}, []):
            with self.replies(self.inventory, self.props, sample), self.assertRaises(ValueError):
                CudaDevice(self.host).processes()

    def test_broken_probe_cannot_fall_back_to_path(self):
        for failure in (FileNotFoundError(), subprocess.TimeoutExpired("probe", 5),
                        subprocess.CalledProcessError(1, "probe")):
            with patch("subprocess.check_output", side_effect=failure) as run, self.assertRaises(ValueError):
                hardware(self.host)
            run.assert_called_once()
