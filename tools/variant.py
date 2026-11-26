"""Build a replacement MLP shard per block for a specific immutable checkpoint."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plugins/qwen"))
from weights import Weights


def build(base, destination, transform, recipe):
    if destination.exists():
        raise ValueError(f"destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    weights = Weights(base, "cpu", 0)
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
        path = Path(stage) / "variant"
        path.mkdir()
        for i in sorted(weights.layers):
            prefix = f"layers.{i}.mlp."
            values = {
                key: weights.get(prefix + key + "_proj.weight")
                for key in ("gate", "up", "down")
            }
            save_file(transform(values), path / f"{i}.safetensors")
        index = Path(base) / "model.safetensors.index.json"
        meta = dict(
            recipe=recipe,
            layers=len(weights.layers),
            index_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),
        )
        (path / "variant.json").write_text(json.dumps(meta, indent=2))
        os.rename(path, destination)


def fused(values):
    return {
        "mlp.gate_up_proj.weight": torch.cat([values["gate"], values["up"]]),
        "mlp.down_proj.weight": values["down"].contiguous(),
    }


def prune_int8(values, fraction):
    gate, up, down = (values[k] for k in ("gate", "up", "down"))
    n = max(1, int(gate.shape[0] * fraction))
    # Every selected channel is shared by gate, up and the corresponding down column.
    importance = (
        gate.float().square().mean(1)
        * up.float().square().mean(1)
        * down.float().square().mean(0)
    )
    indices = importance.topk(n).indices.sort().values
    packed = fused(dict(gate=gate[indices], up=up[indices], down=down[:, indices]))
    out = {}
    for role, weight in packed.items():
        w = weight.float()
        scale = (w.abs().amax(1) / 127).clamp_min(torch.finfo(torch.float32).tiny)
        out[role] = (w / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        out[role + ".scale"] = scale
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--int8-keep", type=float, metavar="FRACTION")
    a = p.parse_args()
    if a.int8_keep is None:
        build(a.base, a.out, fused, {"layout": "gate-up-packed", "dtype": "bf16"})
    else:
        if not 0 < a.int8_keep <= 1:
            p.error("retained fraction must be in (0,1]")
        build(
            a.base,
            a.out,
            lambda w: prune_int8(w, a.int8_keep),
            {
                "layout": "gate-up-packed",
                "dtype": "int8-per-row",
                "retained_fraction": a.int8_keep,
            },
        )
