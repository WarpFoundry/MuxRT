"""Real pipe and process lifetime checks for the installed graph measurement path."""
import sys
from unittest import TestCase
from unittest.mock import patch

from .wire import channel, receive


def child(source):
    return [sys.executable, "-I", "-S", "-B", "-c", "import os,sys,time\n"+source]


class WireTests(TestCase):
    def test_large_and_coalesced_replies(self):
        with channel(child('print(2); print("["+" "*150000+"3]"); print(4)')) as proc:
            rows = [receive(proc) for _ in range(3)]
        self.assertEqual([row for row, _ in rows], [2, [3], 4])
        times = [t for _, t in rows]
        self.assertEqual(times, sorted(times))
        self.assertEqual(proc.returncode, 0)

    def test_partial_line_does_not_reset_deadline(self):
        with self.assertRaisesRegex(TimeoutError, "engine response"):
            with channel(child("os.write(1,b'[');time.sleep(10)")) as proc:
                with patch("builders.graph.wire.monotonic", side_effect=[0, 0, 2]):
                    receive(proc, 1)
        self.assertIsNotNone(proc.returncode)

    def test_missing_newline_and_failed_shutdown(self):
        for source, reason in (("os.write(1,b'1')", "complete reply"),
                               ("print(1);sys.exit(7)", "status 7"),
                               ("os.write(1,b'1\\n2\\n')", "trailing"),
                               ("print(1,flush=True);sys.stdin.read();print(2)", "trailing")):
            with self.subTest(source=source), self.assertRaisesRegex(RuntimeError, reason):
                with channel(child(source)) as proc:
                    receive(proc)
            self.assertIsNotNone(proc.returncode)

    def test_failure_keeps_original_exception(self):
        with self.assertRaisesRegex(ValueError, "invalid answer"):
            with channel(child("time.sleep(10)")) as proc:
                raise ValueError("invalid answer")
        self.assertIsNotNone(proc.returncode)

    def test_bounded_shutdown(self):
        with self.assertRaises(TimeoutError):
            with channel(child("print(1,flush=True);time.sleep(10)"), shutdown=.05) as proc:
                receive(proc)
        self.assertIsNotNone(proc.returncode)
