"""Exercise Radix branch compression, storage accounting and eviction under GPU page pressure."""
from pathlib import Path
import sys

import torch

_REPO = Path(__file__).resolve().parents[2]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime.kv_pages import KVPagePool, PageTable
from runtime.prefix_cache import PrefixCache
from runtime.residency import SessionStorage, storages


def test_radix():
    common = torch.empty(16, dtype=torch.uint8)
    left = torch.empty_like(common)
    right = torch.empty_like(common)
    cache = PrefixCache(32)
    cache.remember([1, 2, 3, 4], "left", [common, left])
    cache.remember([1, 2], "base", [common[2:]])
    assert cache.used == 32
    assert cache.lookup([1, 2, 3, 4], 3) == "base"
    cache.remember([1, 2, 5], "right", [common, right])
    assert cache.evictions == 1 and cache.used == 32
    assert cache.lookup([1, 2, 3, 4], 4) == "base"
    assert cache.lookup([1, 2, 5], 3) == "right"
    assert cache.lookup([1, 6], 2) is None
    assert cache.evict_one() and cache.used == 32
    assert cache.root.children[1].edge == (1, 2, 5)
    assert cache.evict_one() and cache.used == 0 and not cache.root.children


def test_partial_edge_and_complete_checkpoint():
    tensor = torch.empty(16, dtype=torch.uint8)
    cache = PrefixCache(64)
    cache.remember([1, 2], "base", [tensor, tensor[2:]])
    cache.remember([1, 2, 3, 4, 5, 6], "long", [tensor], pooled=[tensor[:1]])
    for seq, limit, matched, restored in [
        ([1], 0, 1, 0),
        ([1, 2, 3, 4, 9], 4, 4, 2),
        ([1, 2, 3, 4, 5, 6], 5, 6, 2),
        ([1, 2, 3, 4, 5, 6, 9], 6, 6, 6),
        ([9], 0, 0, 0),
    ]:
        result = cache.match(seq, limit)
        assert (result.matched_tokens, result.restored_tokens) == (matched, restored)
        assert result.device_bytes == ({"cpu": 16} if restored else {})
    assert cache.used == 16
    cache.evict_one()
    assert cache.match([1, 2, 3, 4, 9], 4).restored_tokens == 0


def test_storage_owners():
    from weakref import ref
    a = torch.empty(16, dtype=torch.uint8)
    page = torch.empty_like(a)
    owners = SessionStorage()
    cache = PrefixCache(32)
    cache.remember([1], "state", [a, page[:1]], pooled=[page])
    assert cache.used == 32 and cache.owned_by_device["cpu"] == 16
    for ident in ["one", "two", "three"]:
        owners.replace(ident, [a, a[:2]])
    assert not owners.shared_bytes(cache.references)
    assert cache.evict_one() and cache.owned_by_device["cpu"] == 0
    assert owners.shared_bytes(cache.references) == {"cpu":16}
    owners.remove("three")
    assert owners.shared_bytes(cache.references) == {"cpu":16}
    assert not owners.private_bytes("two", cache.references)
    owners.replace("one", [])
    assert owners.private_bytes("two", cache.references) == {"cpu":16}
    handle = ref(a)
    del a
    assert handle() is None
    owners.remove("two")
    assert not owners.references and not owners.shared


def test_quota_lending():
    mib = 1 << 20
    cache = PrefixCache(5 * mib)
    held = torch.empty(mib + 1, dtype=torch.uint8)
    cache.remember([1], "hot", [held])
    assert cache.lend(5) == 3
    assert cache.used == mib + 1 and cache.lookup([1], 1) == "hot"
    assert cache.evictions == 0 and cache.revocable_mib() == 0
    # A physical trim permanently lowers the ceiling, independently of this logical loan.
    assert cache.evict_one()
    cache.budget -= held.numel()
    before = cache.budget
    try:
        cache.repay(4)
    except ValueError:
        pass
    else:
        raise AssertionError("oversized grant was accepted")
    assert cache.budget == before and cache.lent_mib == 3
    cache.repay(3)
    assert cache.budget == 5 * mib - held.numel() and cache.lent_mib == 0


def test_live_pages():
    x = torch.arange(8, device="cuda").view(1, 8, 1)
    page_size = x.numel() * x.element_size() * 2
    cache = PrefixCache(2 * page_size)
    pool = KVPagePool(8, 2 * page_size)
    pool.evict_prefix = cache.evict_one
    empty = PageTable((), 0)
    live = pool.append(empty, x, x)
    cache.remember([1], live, [live.pages[0].tensor])
    idle = pool.append(empty, x, x)
    old_address = idle.pages[0].tensor.data_ptr()
    cache.remember([2], idle, [idle.pages[0].tensor])
    del idle
    fresh = pool.append(empty, x + 10, x + 20)
    assert cache.evictions == 2 and not cache.root.children
    assert fresh.pages[0].tensor.data_ptr() == old_address
    assert torch.equal(live.pages[0].tensor[0], x)
    assert torch.equal(fresh.pages[0].tensor[1], x + 20)
    assert pool.allocated == 2 * page_size
    del live, fresh
    torch.cuda.synchronize()
    pool.trim()
    assert pool.allocated == 0


def test_failed_prefix_writeback_preserves_source_and_budget():
    def fail(tokens, state):
        raise OSError("copy failed")

    source = torch.arange(4, dtype=torch.uint8)
    cache = PrefixCache(4, fail)
    cache.remember([1, 2], source, [source])
    candidate = source.clone()
    try:
        cache.remember([1, 3], candidate, [candidate])
    except OSError:
        pass
    else:
        raise AssertionError("writeback failure did not reach the caller")
    assert cache.used == 4 and len(cache.lru) == 1
    assert cache.lookup([1, 2], 2) is source and cache.lookup([1, 3], 2) is None


def test_host_candidates():
    from runtime.prefix_cache import HostPrefixCache

    from mmap import PAGESIZE
    from runtime.host_image import HostImageLayout

    class Codec:
        limit = 2

        def restore_limit(self, limit):
            return min(self.limit, limit)

        def layout(self, state):
            return HostImageLayout([[(state.dtype, state.shape)]])

        def to_host(self, state, layout):
            assert cache.index.used + layout.allocation_bytes <= cache.index.budget
            [[snapshot]] = layout.allocate()
            snapshot.copy_(state)
            return snapshot, storages([snapshot])

        def from_host(self, state):
            return state.clone()

    codec = Codec()
    cache = HostPrefixCache(3 * PAGESIZE, codec)
    hot = PrefixCache(4, cache.save)
    prefix = torch.arange(4, dtype=torch.uint8)
    for i in range(1, 4):
        state = prefix + i
        hot.remember(list(range(i)), state, [state])
    tokens = [0, 1, 2, 4]
    hot.evict_one()
    cold = hot.match(tokens, 3)
    match, info = cache.resolve(tokens, 3, cold, None)
    assert match.matched_tokens == 3 and match.restored_tokens == 2
    assert torch.equal(match.state, prefix + 2) and info["source"] == "host"
    cache.last_read = 4, 4.
    match, info = cache.resolve(tokens, 3, cold, (1, 0.1))
    assert match.state is None and info["host_skipped"] == "recompute_cheaper"
    # Oversize images leave the previous index intact. Capacity pressure drops only LRU images.
    cache.save([7], torch.empty(3 * PAGESIZE + 1, dtype=torch.uint8))
    assert len(cache.index.lru) == 3 and cache.index.used == 3 * PAGESIZE
    assert info["estimated_restore_ms"] == 4.
    cache.save([8], prefix)
    assert cache.index.used == 3 * PAGESIZE and cache.index.lookup([8], 1) is not None


def test_host_image_alignment_and_loan():
    from mmap import PAGESIZE
    from runtime.host_image import HostImageLayout
    from runtime.prefix_cache import HostPrefixCache

    layout = HostImageLayout([[(torch.int8, (3,)), (torch.float32, (1,))]])
    left, right = layout.allocate()[0]
    left.fill_(7)
    right.fill_(1.5)
    assert left.tolist() == [7] * 3 and right.item() == 1.5
    assert right.data_ptr() - left.data_ptr() == 4
    assert layout.payload_bytes == 7 and layout.allocation_bytes == PAGESIZE
    assert left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()

    class Codec:
        def layout(self, size):
            return HostImageLayout([[(torch.int8, (size,))]])

        def to_host(self, size, layout):
            ((tensor,),) = layout.allocate()
            return tensor, storages([tensor])

    mib = 1 << 20
    cache = HostPrefixCache(3 * mib, Codec())
    cache.save([1], mib)
    assert cache.lend(3) == 2
    cache.save([2], 4 * mib)
    assert cache.growth_target() is None
    cache.save([2], 2 * mib)
    assert cache.growth_target() == 0 and cache.index.used == mib
    cache.index.repay(2)
    cache.save([2], 2 * mib)
    assert cache.growth_target() is None and cache.index.used == 3 * mib
    report = cache.trim(1)
    assert report["unmapped_bytes"] == mib and report["cache_released_mib"] == 1
    assert cache.index.lookup([1], 1) is None and cache.index.lookup([2], 1) is not None


if __name__ == "__main__":
    test_failed_prefix_writeback_preserves_source_and_budget()
    test_host_candidates()
    test_host_image_alignment_and_loan()
    test_radix()
    test_partial_edge_and_complete_checkpoint()
    test_storage_owners()
    test_quota_lending()
    test_live_pages()
