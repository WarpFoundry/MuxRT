"""Evict a prefix after two CUDA streams read it, then overwrite its only physical page."""

import argparse
import json
import sys
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parents[2]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from plugins.devices.paged_attention import attend
from runtime.kv_pages import KVPagePool, PageTable
from runtime.prefix_cache import PrefixCache


@torch.inference_mode()
def trial(layout):
    key = torch.arange(32, device="cuda", dtype=torch.bfloat16).reshape(1, 8, 4)
    value = key + 8
    width = 8
    element_bytes = (
        key.shape[-1] + 4
        if layout == "int8-token-head"
        else key.shape[-1] * key.element_size()
    )
    size = 2 * width * element_bytes
    pool = KVPagePool(width, size, layout)
    empty = PageTable((), 0)
    table = pool.append(empty, key, value)
    tensor = table.pages[0].tensor
    original_address = tensor.data_ptr()
    prefix = PrefixCache(size)
    prefix.remember(range(width), table, (), pooled=[tensor])
    del tensor
    expected = attend(key, table, pool)
    slow, fast, writer = [torch.cuda.Stream() for _ in range(3)]
    # Prewarm both streams before exercising the order of completion.
    for stream in (slow, fast):
        with torch.cuda.stream(stream):
            attend(key, table, pool)
    replacement_value = torch.full_like(value, 64.0)
    torch.cuda.synchronize()
    with torch.cuda.stream(slow):
        torch.cuda._sleep(400_000_000)
        slow_result = attend(key, table, pool)
        slow_done = slow.record_event()
    with torch.cuda.stream(fast):
        fast_result = attend(key, table, pool)
    fast.synchronize()
    assert not slow_done.query(), (
        "the independent fast reader must finish before the delayed reader"
    )
    del table
    assert prefix.evict_one()
    pool.trim()
    before = pool.metrics()
    assert before["allocated_bytes"] == before["pending_device_bytes"] == size
    assert before["releasable_bytes"] == 0
    with torch.cuda.stream(writer):
        replacement = pool.append(empty, key, replacement_value)
        assert replacement.pages[0].tensor.data_ptr() == original_address
        new_result = attend(key, replacement, pool)
    writer.synchronize()
    assert slow_done.query()
    assert torch.equal(slow_result, expected) and torch.equal(fast_result, expected)
    torch.testing.assert_close(new_result, replacement_value, atol=0.5, rtol=0.0)
    del replacement
    assert pool.releasable_bytes() == size
    pool.trim()
    assert pool.allocated == 0
    return {
        "fast_finished_while_slow_pending": True,
        "after_eviction": before,
        "both_readers_match_original": True,
        "same_address_reused": True,
        "replacement_matches": True,
        "final_pool_bytes": pool.allocated,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    data = {layout: trial(layout) for layout in ("native", "int8-token-head")}
    args.report.write_text(json.dumps(data, indent=2) + "\n")
