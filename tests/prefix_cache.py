"""Exercise Radix branch compression, storage accounting and eviction under GPU page pressure."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins"))
from runtime.kv_pages import KVPagePool, PageTable
from runtime.prefix_cache import PrefixCache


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
    test_live_pages()
