from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .graph_recovery import interrupt


class PrivateWorker(unittest.TestCase):
    def test_reject_unrelated_process(self):
        server = SimpleNamespace(pid=123, poll=lambda: None)
        with (patch("os.pidfd_open", return_value=12), patch("os.close") as close,
              patch("os.getpgid", return_value=99), patch("signal.pidfd_send_signal") as send):
            with self.assertRaises(RuntimeError):
                interrupt(server, 124, "unused")
            send.assert_not_called()
            close.assert_called_once_with(12)

    def test_same_group_requires_parent_and_executable(self):
        server = SimpleNamespace(pid=123, poll=lambda: None)
        for parent, digest in ((99, "worker"), (123, "other")):
            with (patch("os.pidfd_open", return_value=12), patch("os.close") as close,
                  patch("os.getpgid", return_value=123), patch("signal.pidfd_send_signal") as send,
                  patch("pathlib.Path.read_text", return_value=f"PPid:\t{parent}"),
                  patch("replays.benchmarks.graph_recovery.sha", return_value=digest)):
                with self.assertRaises(RuntimeError):
                    interrupt(server, 124, "worker")
                send.assert_not_called()
                close.assert_called_once_with(12)
