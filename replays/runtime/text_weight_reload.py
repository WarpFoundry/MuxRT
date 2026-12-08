"""Verify that a partially evicted block reloads only its missing checkpoint parameter."""

import argparse
import json
from pathlib import Path
from tests.harness.model_sources import load_qwen_sources

import torch

load_qwen_sources()
from weights import Weights
from runtime.kv_pages import KVPagePool
from plugins.devices.cuda.allocator_trim import trim_cuda_memory
from runtime.residency import storages


def trial(root, variant):
    weights = Weights(root, "cuda", 1024, variant=variant)
    name = "mlp.down_proj.weight"
    key = f"layers.0.{name}"
    block = weights.block(0)
    expected = block[name].cpu()
    peers = {k: v.data_ptr() for k, v in block.items() if k != name}
    protected = set(storages(v for k, v in block.items() if k != name))
    size = block[name].untyped_storage().nbytes()
    del block
    sizes = weights.renewal.sizes_before_trim()
    unit = 1048576
    report = trim_cuda_memory(
        KVPagePool(16, unit),
        None,
        weights.storage,
        protected,
        max(1, size // unit),
        True,
    )
    assert report["removed_weight_bytes"] == size
    weights.renewal.record_release(sizes, report)
    grant = report["released_objects_mib"]["weight/" + key]
    reserved = weights.renewal.loans[key].retained_quota
    assert grant * unit + reserved == size
    before = weights.transfers.bytes_by_role["weights"]
    block = weights.block(0)
    moved = weights.transfers.bytes_by_role["weights"] - before
    source = weights.get(key)
    payload = source.numel() * source.element_size()
    if source.dtype == torch.int8:
        scale = weights.get(key + ".scale")
        payload += scale.numel() * scale.element_size()
    assert moved == payload and torch.equal(block[name].cpu(), expected)
    assert all(block[k].data_ptr() == address for k, address in peers.items())
    del block
    assert weights.renewal.demand() is None
    weights.renewal.step_misses.clear()
    weights.block(0)
    assert weights.renewal.demand()["object"] == "weight/" + key
    before = weights.transfers.bytes_by_role["weights"]
    assert not weights.renewal.renew(key, grant + 1, weights.load_cuda_weight)
    assert weights.renewal.renew(key, grant, weights.load_cuda_weight)
    assert not weights.renewal.renew(key, grant, weights.load_cuda_weight)
    block = weights.block(0)
    assert weights.transfers.bytes_by_role["weights"] - before == payload
    assert torch.equal(block[name].cpu(), expected)
    assert all(block[k].data_ptr() == address for k, address in peers.items())
    return dict(
        recipe=weights.catalog.variant["recipe"],
        parameter=key,
        effective_shape=list(expected.shape),
        reload_bytes=moved,
        materialized_bytes=size,
        retained_peers=len(peers),
        restored_exactly=True,
        renewed_mib=grant,
        retained_quota_bytes=reserved,
        post_grant_transfer_bytes=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("variants", type=Path, nargs="+")
    args = parser.parse_args()
    results = [trial(args.model, variant) for variant in args.variants]
    args.report.write_text(json.dumps(results, indent=2) + "\n")
