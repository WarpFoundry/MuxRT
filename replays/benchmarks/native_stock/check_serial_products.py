"""Track the first BF16 rounding split through the next four projection boundaries."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from check_serial_cache import ROOT, read, serial_panel

WIDTHS = ((2560, 6144), (4096, 2560), (2560, 19456), (9728, 2560), (2560, 6144))


def capture(folder, model):
    from safetensors import safe_open
    from staggered_panel import identity
    import torch

    result = {}
    for label in ("native", "stock"):
        run = json.loads((folder/(label+".json")).read_text())
        run["trials"] = [r["tokens"] for r, in run["trials"]]
        result[label] = run
    if result["native"]["files"] != identity(model)["files"]:
        raise ValueError("different BF16 checkpoint")
    with safe_open(model/"model-00001-of-00003.safetensors", framework="pt") as f:
        embedding = f.get_slice("model.embed_tokens.weight")[198:199, :].float()[0]
        weight = f.get_tensor("model.layers.0.post_attention_layernorm.weight").double()
    rows = []
    panel = serial_panel(result["native"]["tokenizer"])
    for (ids, _), in panel[:16]:
        n = len(ids)
        if not 4 < n <= 32:
            continue
        comparisons = []
        for i, widths in enumerate(WIDTHS):
            for side, width in zip(("in", "out"), widths):
                pair = []
                for label in ("native", "stock"):
                    data = np.fromfile(folder/f"{label}-{n}-{i}-{side}", np.uint16).reshape(2, n, width)
                    if not np.array_equal(*data):
                        raise ValueError("reverse pass differs")
                    pair.append(data[0])
                x, y = pair
                comparisons.append(dict(counts=(x != y).sum(1).tolist(), digests=[sha256(t).hexdigest() for t in pair]))
                if i == 1 and side == "out":
                    residual = (embedding+torch.from_numpy(x[2]).view(torch.bfloat16)).double()
                    precise = residual*torch.rsqrt(residual.square().mean()+1e-6)*weight
                if i == 2 and side == "in":
                    if ids[2] != 198:
                        raise ValueError("changed prompt prefix")
                    errors = [int((precise.bfloat16() != torch.from_numpy(t[2]).view(torch.bfloat16)).sum())
                              for t in pair]
                    offsets = np.where(x[2] != y[2])[0]
                    values = [[int(k), float(precise[k]), int(x[2, k]), int(y[2, k])] for k in offsets]
        rows.append(dict(n=n, comparisons=comparisons, errors=errors, values=values))
    return dict(result, rows=rows)


def check(result):
    ref = read(ROOT, "bf16-scores")
    ref["native"]["worker"] = result["native"]["worker"]
    for label in ("native", "stock"):
        if result[label] != ref[label]:
            raise ValueError("different projection control")
    for n, row in zip((8, 15, 16, 17, 32), result["rows"], strict=True):
        counts = []
        for record, width in zip(row["comparisons"], sum(WIDTHS, ()), strict=True):
            a, b = record["digests"]
            c = record["counts"]
            if row["n"] != n or len(c) != n or not 0 <= min(c) <= max(c) <= width or (a == b) != (not any(c)):
                raise ValueError("projection comparison inconsistent")
            counts.append(sum(c))
        if (counts != [0, 0, 0, 0, 1, 931, 810, 401, 186, 1306] or row["errors"] != [0, 1]
                or row["values"] != [[1908, -0.08276366745890275, 48553, 48554]]):
            raise ValueError("changed post-attention rounding evidence")
        print(n, counts, row["errors"], row["values"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, nargs=2, metavar=("FOLDER", "MODEL"))
    args = parser.parse_args()
    if args.capture:
        result = capture(*args.capture)
        check(result)
        (args.capture[0]/"summary.json").write_text(json.dumps(result)+"\n")
    else:
        check(read(ROOT, "bf16-products"))
