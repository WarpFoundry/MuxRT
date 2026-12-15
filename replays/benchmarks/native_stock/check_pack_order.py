"""Check group order interventions in live NVFP4 prefill against all six controls."""
from argparse import ArgumentParser
import json
from pathlib import Path

from check_pack_sites import DATA, inspect, verify_checkpoint

ROOT = DATA/"order"
WORKER = "c5c8b97045fb674d2c2cbb876e7beb8412dfe1089588703350197553d26a3ca6"
ARMS = ("observe", "attention", "down", "both")


def shapes(panel):
    # Measured dispatches have the same short prompt, then balanced long
    # chunks sharing one row with ongoing decode. The unrecorded warmup
    # may also admit both initial prompts in the first dispatch.
    rows = last = 0
    for (a, _), (b, _) in [panel[0], *panel]:
        turns = (len(b)+318)//319
        if not (1 < len(a) < 128 and len(b)//turns >= 128):
            raise ValueError("unexpected tail compaction")
        rows += len(a)+len(b)+turns
        last += len(a)+2*turns
    return {(rows, last), (rows-1, last-len(panel[0][0][0]))}


def counters(record, mask, panel):
    layers = record["layers"]
    if record["mask"] != mask or len(layers) != 36:
        raise ValueError("different intervention")
    n, tail = (layers[i][0][0]//2560 for i in (0, 35))
    if (n, tail) not in shapes(panel):
        raise ValueError("unexpected row counts")
    totals = [[0]*4 for _ in range(2)]
    for i, layer in enumerate(layers):
        for total, values in zip(totals, layer, strict=True):
            words, unequal, added, rounded = values
            if (any(type(v) is not int for v in values)
                    or words != (tail if i == 35 else n)*2560
                    or not 0 <= rounded <= added <= unequal <= words):
                raise ValueError("invalid residual counters")
            for j, value in enumerate(values):
                total[j] += value
    return totals


def summarize():
    panels = [json.loads((ROOT/"0"/path/"order.json").read_text())["layers"]
              for path in ("", "holdout")]
    for site, label in enumerate(("attention", "down")):
        layers = [list(map(sum, zip(a[site], b[site], strict=True))) for a, b in zip(*panels, strict=True)]
        print(label, "observer total", list(map(sum, zip(*layers, strict=True))),
              "layers 0-4", list(map(sum, zip(*layers[:5], strict=True))),
              "largest rounded counts", sorted(enumerate(layers), key=lambda x: -x[1][-1])[:3])


def runs(path, panel):
    for mask, key in enumerate(ARMS):
        folder = ROOT/str(mask)/path
        record = json.loads((folder/"order.json").read_text())
        print(key, "attention and down counters", counters(record, mask, panel))
        yield key, WORKER, folder


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    verify_checkpoint(args.model)
    results = []
    for held in (False, True):
        print("independent" if held else "original")
        results.append(inspect(args.model, held, runs))
    summarize()
    failed = [name for i, name in enumerate(ARMS[1:]) if any(row[i] for row in results)]
    if failed:
        raise SystemExit("Failed retention: "+", ".join(failed))
