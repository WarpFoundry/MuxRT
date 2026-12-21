import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from .graph_service import memory, run


class ServiceReplay(unittest.TestCase):
    @patch("os.getpgid", side_effect=[10, 10, ProcessLookupError(), 8])
    def test_only_own_workers(self, *_):
        device = Mock()
        device.processes.return_value = {12: 400, 13: 510, 14: 200, 15: 600}
        self.assertEqual(memory(device, SimpleNamespace(pid=10), 2), {12: 400, 13: 510})

    @patch("os.getpgid", return_value=10)
    def test_incomplete_memory_snapshot(self, *_):
        with self.assertRaises(RuntimeError):
            device = Mock()
            device.processes.return_value = {12: 400}
            memory(device, SimpleNamespace(pid=10), 2)

    def test_reject_unequal_order(self):
        for count in [0, 30, 33]:
            with self.assertRaises(ValueError):
                run(None, None, None, 32, count)
