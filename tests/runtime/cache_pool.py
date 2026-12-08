"""Runtime cache management owns page bookkeeping; a device only supplies an allocator."""

import gc
import subprocess
import sys
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime.cache.page_table import PageTable
from runtime.cache.pool import MIB, PagePool, PoolReceipt


class Event:
    def __init__(self):
        self.done = False


class Buffer:
    def __init__(self, spec, size):
        self.spec, self.size = spec, size


class FakeAllocator:
    """Records allocator calls; events complete only when the test says so."""

    def __init__(self):
        self.allocs, self.freed, self.waits = 0, [], []

    def alloc(self, spec):
        self.allocs += 1
        return Buffer(spec, MIB)

    def free(self, buffer):
        self.freed.append(buffer)

    def nbytes(self, buffer):
        return buffer.size

    def fits(self, buffer, spec):
        return buffer.spec == spec

    def event_wait(self, events, buffer):
        self.waits.append(tuple(events))
        return Event()

    def event_done(self, event):
        return event.done


def pool(pages=4):
    allocator = FakeAllocator()
    return PagePool(16, pages * MIB, allocator, layout="kv-hnd"), allocator


class CachePoolTest(unittest.TestCase):
    def test_retired_storage_is_freed_only_after_its_events_complete(self):
        p, allocator = pool(2)
        page = p.take("a", MIB)
        event = page.last_write = Event()
        del page
        gc.collect()
        self.assertEqual(p.metrics()["pending_device_bytes"], MIB)
        p.trim()
        self.assertEqual((p.allocated, allocator.freed), (MIB, []))
        event.done = True
        self.assertEqual(p.releasable_bytes(), MIB)
        p.trim()
        self.assertEqual((p.allocated, len(allocator.freed), p.retired), (0, 1, []))

    def test_reuse_orders_the_new_owner_after_pending_events(self):
        p, allocator = pool()
        page = p.take("a", MIB)
        page.last_write = first = Event()
        del page
        gc.collect()
        reused = p.take("a", MIB)
        self.assertEqual((allocator.allocs, p.reuses, allocator.waits), (1, 1, [(first,)]))
        self.assertIsNotNone(reused.last_write)
        other = p.take("b", MIB)
        self.assertEqual(allocator.allocs, 2)
        del reused, other

    def test_exhaustion_trims_then_evicts_then_fails(self):
        p, _ = pool(1)
        held = p.take("a", MIB)
        evictions = []
        p.evict_prefix = lambda: evictions.append(1) and False
        with self.assertRaises(MemoryError):
            p.take("b", MIB)
        self.assertEqual(evictions, [1])
        del held
        gc.collect()
        self.assertIsNotNone(p.take("b", MIB))

    def test_quota_shrinks_and_grows_within_the_ceiling(self):
        p, _ = pool(4)
        page = p.take("a", MIB)
        self.assertEqual(p.revocable_mib(), 3)
        self.assertEqual(p.revoke(8), 3)
        self.assertEqual((p.budget, p.revocable_mib()), (MIB, 0))
        self.assertEqual(p.growth_mib(MIB), 1)
        p.grow(3)
        with self.assertRaises(ValueError):
            p.grow(1)
        with self.assertRaises(ValueError):
            p.revoke(0)
        self.assertEqual(p.receipt("acme:0"), PoolReceipt("acme:0", "kv-hnd", 4, 1, 3))
        self.assertEqual(p.receipt("acme:0").as_dict()["used_mib"], 1)
        del page

    def test_page_tables_share_tails_by_view_count(self):
        p, _ = pool()
        page = p.take("a", MIB)
        page.written = 3
        table = PageTable((page,), 3)
        self.assertTrue(table.can_extend_tail())
        sibling = table.fork()
        self.assertIsNot(sibling, table)
        self.assertFalse(table.can_extend_tail())
        del sibling
        self.assertTrue(table.can_extend_tail())

    def test_invalid_pools_are_rejected(self):
        for width, budget in ((12, MIB), (16, 0)):
            with self.subTest(width=width), self.assertRaises(ValueError):
                PagePool(width, budget, FakeAllocator())

    def test_cache_management_needs_no_device_library(self):
        code = ("import sys; sys.modules['torch'] = None; sys.modules['triton'] = None\n"
                "import runtime.cache.pool, runtime.cache.page_table, plugin_sdk.cache")
        subprocess.run([sys.executable, "-c", code], check=True,
                       env={"PYTHONPATH": str(_REPO / "src/platform/python")})


if __name__ == "__main__":
    unittest.main()
