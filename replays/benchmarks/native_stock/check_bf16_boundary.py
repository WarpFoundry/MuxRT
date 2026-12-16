"""Replay native CUDA stages with recorded first-layer inputs from the BF16 control."""
from argparse import ArgumentParser
import ctypes as c
import json
from pathlib import Path
import struct

import numpy as np
from safetensors import safe_open
import torch

from staggered_panel import quality_rows, schedule_digest


def audit(model, folder, library, striped=False):
    receipt = json.loads((folder/"receipt.json").read_text())
    ids = quality_rows(model, quality_seed=receipt.get("seed", 408024))[1][receipt.get("lookup", 7)]["tokens"]
    if (receipt["ids"] != schedule_digest(ids) or receipt["before"] != receipt["after"]
            or receipt["policy"]["bf16_reduced"] is not False):
        raise ValueError("invalid reference capture")
    config = json.loads((model/"config.json").read_text())
    h = config["hidden_size"]
    heads, inner = {1024: (16, 3072), 2560: (32, 9728)}[h]
    qd = heads*128
    if striped and h != 2560:
        raise ValueError("striped replay requires 2560 channels")
    if [config[k] for k in ("hidden_size", "num_attention_heads", "num_key_value_heads",
                             "head_dim", "rms_norm_eps", "rope_theta", "intermediate_size")] != [h, heads, 8, 128, 1e-6, 1e6, inner]:
        raise ValueError("expected BF16 Qwen3 geometry")
    n = len(ids)
    if not 1 < n <= 1024:
        raise ValueError("invalid prompt length")
    lib = c.CDLL(str(library.resolve()))
    index = model/"model.safetensors.index.json"
    mapping = json.loads(index.read_text())["weight_map"] if index.exists() else None

    def load_weight(name):
        shard = mapping[name] if mapping else "model.safetensors"
        with safe_open(model/shard, framework="pt", device=0) as f:
            return f.get_tensor(name)

    normalize, attend, activate = ((lib.normalize_rows, lib.attend_rows, lib.activate_rows)
                                   if h == 1024 else (lib.normalize_wide, lib.attend_wide, lib.activate_wide))
    layers = []

    def run(func, *args):
        torch.cuda.synchronize()
        rc = func(n, *(c.c_void_p(a.data_ptr()) if torch.is_tensor(a) else a for a in args))
        if rc:
            raise RuntimeError(f"CUDA status {rc}")

    def matrix(index, side, cols):
        raw = np.fromfile(folder/f"{index}-{side}", np.uint16).reshape(n, cols)
        return torch.from_numpy(raw).view(torch.bfloat16).cuda()

    pos = torch.zeros((n, 2), device="cuda", dtype=torch.int32)
    pos[:, 1] = torch.arange(n, device="cuda")
    pages = torch.arange(64, device="cuda", dtype=torch.int32)
    table = torch.empty(1024*128, device="cuda", dtype=torch.float32)
    src = load_weight("model.embed_tokens.weight")[ids].float()
    norm = torch.empty((n, h), dtype=torch.bfloat16, device="cuda")
    q = torch.empty((n, qd), dtype=torch.bfloat16, device="cuda")
    k = torch.empty((n, 1024), device="cuda", dtype=torch.bfloat16)
    v, out = torch.empty_like(k), torch.empty_like(q)
    act = torch.empty((n, inner), dtype=torch.bfloat16, device="cuda")

    if h == 2560:
        workspace = torch.empty(4 << 20, device="cuda", dtype=torch.uint8)

    def projections(layer):
        result = {}
        for i, (label, names, rows, cols) in enumerate((
                ("qkv", ("self_attn.q", "self_attn.k", "self_attn.v"), qd+2048, h),
                ("output", ("self_attn.o",), h, qd),
                ("gate_up", ("mlp.gate", "mlp.up"), 2*inner, h),
                ("down", ("mlp.down",), h, inner))):
            weights = torch.cat([load_weight(f"model.layers.{layer}.{name}_proj.weight")
                                 for name in names])
            if weights.dtype != torch.bfloat16 or weights.shape != (rows, cols):
                raise ValueError("bad projection")
            output = torch.empty((n, rows), device="cuda", dtype=torch.bfloat16)
            run(lib.project_wide, rows, cols, weights, matrix(4*layer+i, "x", cols), output, workspace)
            result[label] = differences(output, matrix(4*layer+i, "y", rows))
        return result

    def weight(layer, name):
        w = load_weight(f"model.layers.{layer}.{name}.weight")
        size = 128 if name.startswith("self_attn") else h
        if w.dtype != torch.bfloat16 or w.shape != (size,):
            raise ValueError("invalid normalization weight")
        return w

    def differences(a, b):
        return int((a.view(torch.uint16) != b.view(torch.uint16)).sum())

    run(normalize, 0, src, weight(0, "input_layernorm"), norm, None)
    with (folder/"attention").open("rb") as f:
        for j in range(3):
            if struct.unpack("<II", f.read(8)) != (n, j):
                raise ValueError("unexpected attention geometry")
            counts = dict(input=differences(norm, matrix(4*j, "x", h)))
            if h == 2560:
                counts.update(projections(j))
            run(attend, pos, pages, table, matrix(4*j, "y", qd+2048),
                weight(j, "self_attn.q_norm"), weight(j, "self_attn.k_norm"), q, k, v, out)
            for tag, tensor in zip(("q", "k", "v", "attention"), (q, k, v, out)):
                raw = np.fromfile(f, np.uint16, tensor.numel()).reshape(tensor.shape)
                counts[tag] = differences(tensor, torch.from_numpy(raw).view(torch.bfloat16).cuda())
            run(normalize, 3 if striped else 1, src, weight(j, "post_attention_layernorm"), norm,
                matrix(4*j+1, "y", h))
            counts["post"] = differences(norm, matrix(4*j+2, "x", h))
            run(activate, matrix(4*j+2, "y", 2*inner), act)
            counts["activation"] = differences(act, matrix(4*j+3, "x", inner))
            layers.append(counts)
            if j < 2:
                run(normalize, 2, src, weight(j+1, "input_layernorm"), norm,
                    matrix(4*j+3, "y", h))
        if f.read(1):
            raise ValueError("extra attention data")
    return dict(receipt=receipt, rows=n, differences=layers, striped=striped)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("model", "folder", "library"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--striped", action="store_true")
    result = audit(**vars(parser.parse_args()))
    print(json.dumps(result))
    if any(any(row.values()) for row in result["differences"]):
        raise SystemExit(1)
