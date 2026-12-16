"""Stream selected dense BF16 weights to projection_rows on stdin."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys


def extract(root, output):
    index = root / "model.safetensors.index.json"
    files = json.loads(index.read_text())["weight_map"] if index.exists() else None
    cfg = json.loads((root / "config.json").read_text())
    h, inner = cfg["hidden_size"], cfg["intermediate_size"]
    heads = cfg["num_attention_heads"]
    dim = cfg.get("head_dim", h // heads)
    q, kv = dim * heads, dim * cfg["num_key_value_heads"]
    groups = [[("self_attn.q", q, h), ("self_attn.k", kv, h),
               ("self_attn.v", kv, h)], [("self_attn.o", h, q)],
              [("mlp.down", h, inner)]]
    profile = (q + 2*kv, h, q, inner)
    if profile not in {(6144, 2560, 4096, 9728), (4096, 1024, 2048, 3072),
                       (6144, 2048, 2048, 8192)}:
        raise ValueError("unsupported projection_rows geometry")
    if h != 2560:
        groups.append([("mlp.gate", inner, h), ("mlp.up", inner, h)])
    layers = cfg["num_hidden_layers"]
    for projections in groups:
        for layer in (i*(layers-1)//5 for i in range(6)):
            for proj, rows, k in projections:
                name = f"model.layers.{layer}.{proj}_proj.weight"
                path = (root / (files[name] if files is not None else "model.safetensors")).resolve()
                if not path.is_relative_to(root) or path.suffix != ".safetensors":
                    raise ValueError("invalid shard")
                with path.open("rb") as f:
                    length = int.from_bytes(f.read(8), "little")
                    if not 0 < length <= 100_000_000:
                        raise ValueError("invalid header size")
                    header = json.loads(f.read(length))[name]
                    a, b = header["data_offsets"]
                    if (header["dtype"] != "BF16" or header["shape"] != [rows, k]
                            or a < 0 or b-a != rows*k*2):
                        raise ValueError(f"invalid {name}")
                    f.seek(a, 1)
                    data = f.read(b-a)
                    if len(data) != b-a:
                        raise ValueError(f"truncated {name}")
                    output.write(data)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    extract(parser.parse_args().model.resolve(), sys.stdout.buffer)
