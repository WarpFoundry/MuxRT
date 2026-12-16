"""Feed Qwen3-4B BF16 gate/up tensors in layer order to the CUDA probe."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess


def tensors(model):
    shards = json.loads((model/"model.safetensors.index.json").read_text())["weight_map"]
    for i in range(36):
        for op in ("gate", "up"):
            name = f"model.layers.{i}.mlp.{op}_proj.weight"
            with (model/shards[name]).open("rb") as f:
                size = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(size))[name]
                start, end = header["data_offsets"]
                if (header["dtype"] != "BF16" or header["shape"] != [9728, 2560]
                        or end-start != 9728*2560*2 or start < 0):
                    raise ValueError(name)
                f.seek(8+size+start)
                data = f.read(end-start)
                if len(data) != end-start:
                    raise ValueError("truncated tensor")
                yield data


def run(model, binary):
    digest = sha256()
    with subprocess.Popen([binary], stdin=subprocess.PIPE) as proc:
        for data in tensors(model):
            digest.update(data)
            proc.stdin.write(data)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("probe failed")
    print("weights", digest.hexdigest())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("binary", type=Path)
    run(**vars(parser.parse_args()))
