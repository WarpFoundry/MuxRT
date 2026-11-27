"""Verify that a partially evicted block reloads only its missing checkpoint parameter."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins/qwen"))
from weights import Weights
from runtime.placement import storages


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
    assert weights.storage.shrink("cuda", size, protected) == size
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
    return dict(
        recipe=weights.catalog.variant["recipe"],
        parameter=key,
        effective_shape=list(expected.shape),
        reload_bytes=moved,
        materialized_bytes=size,
        retained_peers=len(peers),
        restored_exactly=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("variants", type=Path, nargs="+")
    args = parser.parse_args()
    results = [trial(args.model, variant) for variant in args.variants]
    args.report.write_text(json.dumps(results, indent=2) + "\n")
