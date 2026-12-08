"""Physical backing ownership, including shared and graph-protected tensor views."""
from pathlib import Path
import sys

import torch

_REPO = Path(__file__).resolve().parents[2]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from runtime.residency import WeightResidency, storages


def test_shared_views():
    backing = torch.ones(256)
    extra = torch.zeros(128)
    storage = WeightResidency({"cpu": 2048})
    assert storage.retain("cpu", "projection", {"weight": backing[:16]})
    assert storage.retain("cpu", "alias", {"weight": backing[16:]})
    assert storage.retain("cpu", "reloadable", {"weight": extra})
    assert storage.bytes_by_device["cpu"] == 1536
    protected = set(storages([backing[32:64]]))
    assert storage.reclaimable("cpu", protected) == 512
    assert storage.shrink("cpu", 2048, protected) == 512
    assert storage.get("cpu", "projection") is not None
    assert storage.get("cpu", "alias") is not None
    assert not storage.retain("cpu", "refill", {"weight": extra})
    assert storage.release("cpu", "projection") == 0
    assert storage.release("cpu", "alias") == 1024


def test_release_matches_requested_size():
    storage = WeightResidency({"cpu": 4096})
    for name, size in [("quarter", 256), ("one", 1024), ("two", 2048)]:
        assert storage.retain("cpu", name, {"weight": torch.zeros(size, dtype=torch.uint8)})
    assert storage.shrink("cpu", 1024) == 1024
    assert storage.get("cpu", "one") is None
    assert storage.shrink("cpu", 512) == 2048
    assert storage.get("cpu", "quarter") is not None
    assert storage.shrink("cpu", 100) == 256


def test_fractional_weight_loan():
    from runtime.renewal import MIB, WeightRenewal

    sizes = {"left": MIB * 3 // 4, "right": MIB // 2}
    storage = WeightResidency({"cpu": sum(sizes.values())})
    loan = WeightRenewal(storage, "cpu", lambda: None)
    def load(key):
        return torch.empty(sizes[key], dtype=torch.uint8)
    for key in sizes:
        storage.retain("cpu", key, {"weight": load(key)})
    before = loan.sizes_before_trim()
    storage.shrink("cpu", sum(sizes.values()))
    # This receipt also includes a page and a separately restorable graph.
    report = dict(released_mib=3, page_released_mib=1, released_objects_mib={"graph": 1})
    loan.record_release(before, report)
    assert report["released_objects_mib"] == {"graph": 1, "weight/left": 1}
    assert loan.pool_bytes() == (MIB // 4, 0)
    loan.record_miss("cpu", "left")
    loan.record_miss("cpu", "right")
    assert loan.demand() is None
    loan.step_misses.clear()
    loan.record_miss("cpu", "right")
    assert loan.demand() == {"object": "weight/left"}
    loan.record_miss("cpu", "left")
    assert loan.demand()["setup_ms"] >= 0
    def fail_second(key):
        if key == "right":
            raise torch.OutOfMemoryError("test restore")
        return load(key)
    assert not loan.renew("left", 1, fail_second) and not storage.groups
    assert loan.pool_bytes() == (MIB // 4, 0)
    assert loan.renew("left", 1, load)
    assert loan.pool_bytes() == (sum(sizes.values()), sum(sizes.values()))
    assert not loan.renew("left", 1, load) and storage.remaining["cpu"] == 0
    storage.retain("cpu", "alias", storage.get("cpu", "left"))
    before = loan.sizes_before_trim()
    assert storage.release("cpu", "left") == 0
    loan.record_release(before, {"released_mib": 0})
    assert loan.pool_bytes() == (sizes["right"], sizes["right"])


def fragmented_cuda_weights(with_spare_segment):
    from runtime.kv_pages import KVPagePool
    from plugins.devices.cuda.allocator_trim import trim_cuda_memory

    unit = 1048576
    storage = WeightResidency({"cuda": 4 * unit})
    for key, size in [("pinned", unit), ("sibling", unit)] + (
        [("spare", 2 * unit)] if with_spare_segment else []
    ):
        assert storage.retain("cuda", key, {"weight": torch.zeros(size, dtype=torch.uint8, device="cuda")})
    pinned = storage.get("cuda", "pinned")["weight"]
    protected = set(storages([pinned]))
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    report = trim_cuda_memory(KVPagePool(16, unit), None, storage, protected, 1, True)
    assert torch.count_nonzero(pinned).item() == 0 and storage.get("cuda", "pinned") is not None
    if with_spare_segment:
        assert report["segment_weight_bytes"] == 2 * unit
        assert report["released_mib"] == 3 and report["allocator_returned_bytes"] >= 3 * unit
    else:
        assert report["removed_weight_bytes"] == unit
        assert report["released_mib"] == report["allocator_returned_bytes"] == 0
    return report


if __name__ == "__main__":
    test_shared_views()
    test_release_matches_requested_size()
    test_fractional_weight_loan()
    if torch.cuda.is_available() and torch.cuda.get_allocator_backend() == "native":
        for spare in (False, True):
            torch.cuda.empty_cache()
            print(fragmented_cuda_weights(spare))
