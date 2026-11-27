"""Physical backing ownership, including shared and graph-protected tensor views."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins"))
from runtime.placement import WeightResidency, storages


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
    assert storage.shrink("cpu", 100) == 256
    assert storage.get("cpu", "two") is not None


if __name__ == "__main__":
    test_shared_views()
    test_release_matches_requested_size()
