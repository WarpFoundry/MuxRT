"""Stream selected Qwen3-4B BF16 weights to projection_rows on stdin."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys


def extract(root, output):
    files = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    groups = [[("self_attn.q", 4096, 2560), ("self_attn.k", 1024, 2560),
               ("self_attn.v", 1024, 2560)], [("self_attn.o", 2560, 4096)],
              [("mlp.down", 2560, 9728)]]
    for projections in groups:
        for layer in (0, 7, 14, 21, 28, 35):
            for proj, rows, k in projections:
                name = f"model.layers.{layer}.{proj}_proj.weight"
                path = (root / files[name]).resolve()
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
