"""Verify private reservation, write ordering and cancellation for retained buffers."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from plugins.common.memory.deferred_snapshot import DeferredSnapshot


class DeferredSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.buffer = [1]
        self.copies = []

        def copy(destination, source):
            self.copies.append(source[0])
            destination[:] = source

        self.slot = DeferredSnapshot(self.buffer, reserve=lambda _: [None], copy=copy)

    def test_resume_without_another_writer_avoids_both_copies(self):
        with self.slot.hold() as saved:
            self.assertIsNot(saved, self.buffer)
        self.slot.before_write()
        self.assertEqual(self.copies, [])

    def test_out_of_order_resume_preserves_the_other_suspended_session(self):
        first = self.slot.hold()
        first.__enter__()
        self.slot.before_write()
        self.buffer[:] = [2]
        second = self.slot.hold()
        second.__enter__()
        first.__exit__(None, None, None)
        self.assertEqual(self.buffer, [1])
        second.__exit__(None, None, None)
        self.assertEqual(self.buffer, [2])
        self.assertEqual(self.copies, [1, 2, 1, 2])

    def test_two_readers_of_the_same_version_resume_after_an_overwrite(self):
        first, second = self.slot.hold(), self.slot.hold()
        first.__enter__()
        second.__enter__()
        self.slot.before_write()
        self.buffer[:] = [3]
        for reader in (second, first):
            reader.__exit__(None, None, None)
            self.assertEqual(self.buffer, [1])
            self.slot.before_write()
            self.buffer[:] = [4]

    def test_allocation_failure_leaves_an_earlier_reader_intact(self):
        def exhausted(_):
            raise MemoryError()

        with self.slot.hold():
            self.slot.reserve = exhausted
            with self.assertRaises(MemoryError), self.slot.hold():
                self.fail("reservation unexpectedly succeeded")
            self.assertEqual(self.copies, [])
            self.slot.before_write()
            self.buffer[:] = [2]
        self.assertEqual(self.buffer, [1])

    def test_cancelled_snapshot_neither_restores_nor_displaces_its_peer(self):
        def session():
            with self.slot.hold():
                yield
        first = session()
        next(first)
        self.slot.before_write()
        self.buffer[:] = [2]
        second = session()
        next(second)
        first.close()
        second.close()
        self.slot.before_write()
        self.assertEqual(self.copies, [1])
        self.assertEqual(self.buffer, [2])
