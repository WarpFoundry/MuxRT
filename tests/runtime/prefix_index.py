"""Shared-page prefix index: sessions borrow pages, tails copy on write, LRU feeds the pool."""

import gc
import subprocess
import sys
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime.cache.page_table import PageTable
from runtime.cache.pool import MIB, PagePool
from runtime.cache.prefix_index import SharedPrefixIndex

NS = SharedPrefixIndex.namespace("qwen3-4b@r1", "kv-hnd")


class Buffer:
    def __init__(self, spec):
        self.spec = spec


class FakeAllocator:
    def __init__(self):
        self.allocs, self.freed = 0, []

    def alloc(self, spec):
        self.allocs += 1
        return Buffer(spec)

    def free(self, buffer):
        self.freed.append(buffer)

    def nbytes(self, buffer):
        return MIB

    def fits(self, buffer, spec):
        return buffer.spec == spec

    def event_wait(self, events, buffer):
        return None

    def event_done(self, event):
        return True


def fill(pool, length):
    """A session's table of ``length`` tokens, every page written up to its share."""
    pages = []
    for start in range(0, length, pool.width):
        page = pool.take("kv", MIB)
        page.written = min(pool.width, length - start)
        pages.append(page)
    return PageTable(tuple(pages), length)


class PrefixIndexTest(unittest.TestCase):
    def setUp(self):
        self.allocator = FakeAllocator()
        self.pool = PagePool(16, 8 * MIB, self.allocator, layout="kv-hnd")
        self.index = SharedPrefixIndex(self.pool)

    def test_two_sessions_share_the_system_prompt_pages(self):
        prompt = list(range(40))
        table = fill(self.pool, 40)
        self.index.insert(NS, prompt, table)
        del table
        a = self.index.match(NS, prompt + [900, 901])
        b = self.index.match(NS, prompt + [700])
        self.assertEqual((a.tokens, b.tokens), (40, 40))
        self.assertEqual([id(p) for p in a.table.pages], [id(p) for p in b.table.pages])
        self.assertEqual(self.allocator.allocs, 3)
        # 40 = 2 sealed pages + a partial tail that both sessions copy before writing.
        self.assertEqual((a.hit_pages, a.cow_pages), (3, 1))
        self.assertFalse(a.table.can_extend_tail())
        receipt = self.index.receipt()
        self.assertEqual((receipt["hits"], receipt["prefix_hit_tokens"], receipt["cow_pages"]),
                         (2, 80, 2))
        self.assertEqual((receipt["entries"], receipt["shared_pages"]), (1, 3))

    def test_page_aligned_prefix_needs_no_copy(self):
        self.index.insert(NS, range(32), fill(self.pool, 32))
        hit = self.index.match(NS, list(range(32)) + [1])
        self.assertEqual((hit.tokens, hit.cow_pages, hit.table.partial_tail), (32, 0, None))

    def test_stateless_entries_serve_shorter_matches_by_cutting(self):
        self.index.insert(NS, range(40), fill(self.pool, 40))
        hit = self.index.match(NS, list(range(20)) + [999])
        self.assertEqual((hit.tokens, hit.hit_pages, hit.cow_pages), (20, 2, 1))
        self.assertEqual(hit.table.length, 20)
        self.assertIsNone(self.index.match(NS, [999]))
        self.assertEqual(self.index.match(NS, range(40), limit=33).tokens, 33)

    def test_stateful_entries_serve_only_their_exact_length(self):
        self.index.insert(NS, range(16), fill(self.pool, 16), state="snap16")
        self.index.insert(NS, range(40), fill(self.pool, 40), state="snap40")
        hit = self.index.match(NS, list(range(30)) + [5])
        self.assertEqual((hit.tokens, hit.state), (16, "snap16"))
        self.assertEqual(self.index.match(NS, list(range(41))).state, "snap40")

    def test_variants_and_state_formats_never_share(self):
        self.index.insert(NS, range(16), fill(self.pool, 16))
        for ns in (SharedPrefixIndex.namespace("qwen3-4b@r2", "kv-hnd"),
                   SharedPrefixIndex.namespace("qwen3-4b@r1", "kv-nhd")):
            with self.subTest(ns=ns):
                self.assertIsNone(self.index.match(ns, range(16)))
        with self.assertRaises(ValueError):
            SharedPrefixIndex.namespace("", "kv-hnd")
        with self.assertRaises(ValueError):
            self.index.insert(NS, range(3), fill(self.pool, 4))

    def test_eviction_retires_unheld_pages_and_reinsert_hits_again(self):
        self.index.insert(NS, range(32), fill(self.pool, 32))
        gc.collect()
        self.assertEqual(len(self.pool.retired), 0)
        self.assertTrue(self.index.evict_one())
        gc.collect()
        self.assertEqual((len(self.index), len(self.pool.retired)), (0, 2))
        self.assertIsNone(self.index.match(NS, range(32)))
        self.assertFalse(self.index.evict_one())
        self.index.insert(NS, range(32), fill(self.pool, 32))
        self.assertEqual((self.pool.reuses, self.allocator.allocs), (2, 2))
        self.assertEqual(self.index.match(NS, range(32)).tokens, 32)

    def test_lru_entry_goes_first_and_the_trie_stays_compressed(self):
        self.index.insert(NS, [1, 2, 3], fill(self.pool, 3))
        self.index.insert(NS, [1, 2, 4], fill(self.pool, 3))
        self.index.match(NS, [1, 2, 3])
        self.index.evict_one()
        # Only the shared [1, 2] survives for the evicted branch, cut from the kept entry.
        self.assertEqual(self.index.match(NS, [1, 2, 4]).tokens, 2)
        self.assertEqual(self.index.match(NS, [1, 2, 3]).tokens, 3)
        root = self.index.roots[NS]
        (only,) = root.children.values()
        self.assertEqual(only.edge, (1, 2, 3))

    def test_exhausted_pool_evicts_prefixes_before_failing(self):
        self.index.insert(NS, range(64), fill(self.pool, 64))
        self.index.insert(NS, [7] * 64, fill(self.pool, 64))
        session = self.index.match(NS, range(64))
        held = [self.pool.take("other", MIB) for _ in range(4)]
        # The unheld, least recently used prefix went first and freed exactly enough.
        self.assertEqual(self.index.receipt()["evictions"], 1)
        # The session still holds the other prefix's pages; dropping it frees nothing more.
        with self.assertRaises(MemoryError):
            self.pool.take("other", MIB)
        self.assertEqual(self.index.receipt()["evictions"], 2)
        del session, held

    def test_index_needs_no_device_library(self):
        code = ("import sys; sys.modules['torch'] = None; sys.modules['triton'] = None\n"
                "from plugin_sdk.cache import SharedPrefixIndex")
        subprocess.run([sys.executable, "-c", code], check=True,
                       env={"PYTHONPATH": str(_REPO / "src/platform/python")})


if __name__ == "__main__":
    unittest.main()
