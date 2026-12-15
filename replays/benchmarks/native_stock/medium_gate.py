"""Compare gate cache widths 17-32 under matched full BF16 reductions."""
from argparse import ArgumentParser
import json
from pathlib import Path
import struct
import subprocess

from staggered_panel import identity
from tail_replay import fixture, run


def prompts(tokenizer):
    data = fixture("native")
    for n in range(17, 33):
        yield [data[n-17][1][-n:]]
        yield [data[0][1][:n//2], data[1][1][:(n+1)//2]]


def offsets(model):
    index = json.loads((model/"model.safetensors.index.json").read_text())["weight_map"]
    for layer in range(36):
        for site in ("gate", "up"):
            key = f"model.layers.{layer}.mlp.{site}_proj.weight"
            path = model/index[key]
            with path.open("rb") as f:
                length, = struct.unpack("<Q", f.read(8))
                info = json.loads(f.read(length))[key]
                if info["shape"] != [9728, 2560] or info["dtype"] != "BF16":
                    raise ValueError("unexpected gate matrix")
                yield f"{path}\n{length+8+info['data_offsets'][0]}\n"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("model", "old", "new", "probe", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = identity(args.model)
    diff = subprocess.check_output([args.probe], input="".join(offsets(args.model)), text=True)
    result["comparisons"] = [list(map(int, row.split())) for row in diff.splitlines()]
    for label, cli in (("old1", args.old), ("new1", args.new), ("new2", args.new), ("old2", args.old)):
        result[label] = run(args.model, cli, prompts)
        print(label, flush=True)
    args.output.write_text(json.dumps(result)+"\n")
