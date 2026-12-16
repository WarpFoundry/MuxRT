"""Replay native CUDA stages with recorded first-layer inputs from the BF16 control."""
from argparse import ArgumentParser
import ctypes as c
import json
from pathlib import Path
import struct

import numpy as np
from safetensors.torch import load_file
import torch

from staggered_panel import quality_rows, schedule_digest


def audit(model, folder, library):
    ids = quality_rows(model, quality_seed=408024)[1][7]["tokens"]
    receipt = json.loads((folder/"receipt.json").read_text())
    if (receipt["ids"] != schedule_digest(ids) or receipt["before"] != receipt["after"]
            or receipt["policy"]["bf16_reduced"] is not False):
        raise ValueError("invalid reference capture")
    config = json.loads((model/"config.json").read_text())
    if [config[k] for k in ("hidden_size", "num_attention_heads", "num_key_value_heads",
                             "head_dim", "rms_norm_eps", "rope_theta")] != [1024, 16, 8, 128, 1e-6, 1e6]:
        raise ValueError("expected the small BF16 Qwen3 geometry")
    n = len(ids)
    if not 1 < n <= 1024:
        raise ValueError("invalid prompt length")
    lib = c.CDLL(str(library.resolve()))
    weights = load_file(str(model/"model.safetensors"), device="cuda")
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
    src = weights["model.embed_tokens.weight"][ids].float()
    norm = torch.empty((n, 1024), dtype=torch.bfloat16, device="cuda")
    q = torch.empty((n, 2048), dtype=torch.bfloat16, device="cuda")
    k, v, out = torch.empty_like(norm), torch.empty_like(norm), torch.empty_like(q)
    act = torch.empty((n, 3072), dtype=torch.bfloat16, device="cuda")

    def weight(layer, name):
        tensor = weights[f"model.layers.{layer}.{name}.weight"]
        size = 128 if name.startswith("self_attn") else 1024
        if tensor.dtype != torch.bfloat16 or tensor.shape != (size,):
            raise ValueError("invalid normalization weight")
        return tensor

    def differences(a, b):
        return int((a.view(torch.uint16) != b.view(torch.uint16)).sum())

    run(lib.normalize_rows, 0, src, weight(0, "input_layernorm"), norm, None)
    with (folder/"attention").open("rb") as f:
        for j in range(3):
            if struct.unpack("<II", f.read(8)) != (n, j):
                raise ValueError("unexpected attention geometry")
            counts = dict(input=differences(norm, matrix(4*j, "x", 1024)))
            run(lib.attend_rows, pos, pages, table, matrix(4*j, "y", 4096),
                weight(j, "self_attn.q_norm"), weight(j, "self_attn.k_norm"), q, k, v, out)
            for tag, tensor in zip(("q", "k", "v", "attention"), (q, k, v, out)):
                raw = np.fromfile(f, np.uint16, tensor.numel()).reshape(tensor.shape)
                counts[tag] = differences(tensor, torch.from_numpy(raw).view(torch.bfloat16).cuda())
            run(lib.normalize_rows, 1, src, weight(j, "post_attention_layernorm"), norm,
                matrix(4*j+1, "y", 1024))
            counts["post"] = differences(norm, matrix(4*j+2, "x", 1024))
            run(lib.activate_rows, matrix(4*j+2, "y", 6144), act)
            counts["activation"] = differences(act, matrix(4*j+3, "x", 3072))
            layers.append(counts)
            if j < 2:
                run(lib.normalize_rows, 2, src, weight(j+1, "input_layernorm"), norm,
                    matrix(4*j+3, "y", 1024))
        if f.read(1):
            raise ValueError("extra attention data")
    return dict(receipt=receipt, rows=n, differences=layers)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("model", "folder", "library"):
        parser.add_argument(name, type=Path)
    result = audit(**vars(parser.parse_args()))
    print(json.dumps(result))
    if any(any(row.values()) for row in result["differences"]):
        raise SystemExit(1)
