"""Exercise Radix branch compression, storage accounting and eviction under GPU page pressure."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins"))
from runtime.kv_pages import KVPagePool, PageTable
from runtime.prefix_cache import PrefixCache
from runtime.placement import SessionStorage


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


if __name__ == "__main__":
    test_radix()
    test_partial_edge_and_complete_checkpoint()
    test_storage_owners()
    test_quota_lending()
    test_live_pages()
