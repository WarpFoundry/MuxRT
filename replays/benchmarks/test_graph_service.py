import unittest
from types import SimpleNamespace
from unittest.mock import patch

from .graph_service import memory, run


class ServiceReplay(unittest.TestCase):
    @patch("subprocess.check_output", return_value="12, 400\n13, 510\n14, 200\n15, 600\n")
    @patch("os.getpgid", side_effect=[10, 10, ProcessLookupError(), 8])
    def test_only_own_workers(self, *_):
        self.assertEqual(memory(SimpleNamespace(pid=10), 2), {12: 400, 13: 510})

    @patch("subprocess.check_output", return_value="12, 400\n")
    @patch("os.getpgid", return_value=10)
    def test_incomplete_memory_snapshot(self, *_):
        with self.assertRaises(RuntimeError):
            memory(SimpleNamespace(pid=10), 2)

    def test_reject_unequal_order(self):
        for count in [0, 30, 33]:
            with self.assertRaises(ValueError):
                run(None, None, None, 32, count)
