"""Audit first-token changes and both paths out of every NVFP4 down projection."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from check_down_reduction import BINARY, SPAN, audit, controls, quality_rows, read, schedule, score
from check_down_tiles import TILED, WORKER
from staggered_panel import schedule_digest

OBSERVER = "d25ea0ea72fcdfbc221f1b80ef1fb89f75bd5a86effa2d51d04ca7f8997f8ee1"


def trace(row, length, counts):
    tokens = row["tokens"]
    if len(tokens) != 37 or len(row["sites"]) != 36:
        raise ValueError("incomplete layer sweep")
    flips = []
    for layer, site in enumerate(row["sites"]):
        idx, n, changed, kept, codes, scales, offset = site
        expected = 1 if layer == 35 and length >= 128 else length
        if (idx != layer or n != expected or not 0 <= kept <= changed <= n*2560
                or not 0 <= codes <= n*2560 or not 0 <= scales <= n*160
                or not 0 <= offset <= n*2560 or (offset == n*2560) != (codes == scales == 0)
                or (codes or scales) and (not changed or layer == 35)):
            raise ValueError("invalid down projection trace")
        counts.update(dict(down=changed, residual=kept, codes=codes, scales=scales))
        # The following QKV uses the unrounded sum. The post-attention
        # skip path consumes its BF16 rounding. The final readout is separate.
        if layer == 35:
            route = "terminal"
        elif codes or scales:
            route = "both" if kept else "packed"
        else:
            route = "residual" if kept else "absorbed"
        if changed:
            counts[route+" sites"] += 1
        if tokens[layer] != tokens[layer+1]:
            if not changed or route == "absorbed":
                raise ValueError("first token changed without a surviving difference")
            counts[route+" flips"] += 1
            flips.append(layer)
    counts["endpoint changes"] += tokens[0] != tokens[-1]
    counts["intermediate changes"] += bool(flips)
    return flips


def verify(model, run, holdout):
    name = "holdout" if holdout else "original"
    rows = run[name]["rows"]
    panel = schedule(model, True, holdout=holdout)
    tasks = quality_rows(model, holdout=holdout)
    if run[name]["panel"] != schedule_digest(panel) or len(rows) != len(panel)*2:
        raise ValueError("different prompts")

    def streams(folder, worker):
        path = folder/"holdout" if holdout else folder
        return audit("nvfp4", "quality-final", panel, candidate=path, worker=worker, bf16_cap=256)[1]

    base, end = streams(SPAN, BINARY), streams(TILED, WORKER)
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    refs = [base, *(pairs for _, _, pairs in controls(panel, holdout))]
    correct = [score(tokenizer, *tasks, pairs)[0] for pairs in refs]
    after = score(tokenizer, *tasks, end)[0]
    counts = Counter()
    misses = [0]*37
    for k, row in enumerate(rows):
        i, j = divmod(k, 2)
        key = tasks[j][i]["id"]
        tokens = row["tokens"]
        if tokens[0] != base[i][j][0] or tokens[-1] != end[i][j][0]:
            raise ValueError(f"{name} {key} differs from an archived endpoint")
        flips = trace(row, len(panel[i][j][0]), counts)
        valid = {pairs[i][j][0] for pairs, grades in zip(refs, correct, strict=True) if grades[j][i]}
        if valid:
            for layer, token in enumerate(tokens):
                misses[layer] += token not in valid
        if (valid and not correct[0][j][i]) or correct[0][j][i] != after[j][i]:
            reachable = [limit for limit, t in enumerate(tokens) if t in valid]
            print(name, key, "flips", flips, "matches a successful reference", len(reachable))
    print(name, counts)
    return misses


def isolate(run, routes):
    if (routes["worker"] != "9aa50f9b83ffe5713721408edee7ce9365e231aaa4ab3fec46802c03dc1f29c6"
            or any(routes[k] != run[k] for k in ("files", "gpu"))):
        raise ValueError("different intervention worker, GPU or weights")
    layers = Counter()
    outcomes = Counter()
    for name in ("original", "holdout"):
        if routes[name]["panel"] != run[name]["panel"]:
            raise ValueError("different intervention prompts")
        records = iter(routes[name]["rows"])
        for k, row in enumerate(run[name]["rows"]):
            tokens = row["tokens"]
            for layer in range(35):
                old, new = tokens[layer:layer+2]
                if old == new:
                    continue
                i, j, packed, skip = next(records)
                if (i, j) != (k, layer):
                    raise ValueError("missing intervention")
                _, _, _, kept, codes, scales, _ = row["sites"][layer]
                if not kept and (packed, skip) != (new, old):
                    raise ValueError("unexpected skip path effect")
                if not (codes or scales) and (packed, skip) != (old, new):
                    raise ValueError("unexpected packed path effect")
                layers[layer] += 1
                outcomes[packed == new, skip == new] += 1
        if next(records, None) is not None:
            raise ValueError("unexpected intervention")
    print("transition layers", layers)
    print("reproduced by packed and skip paths individually", outcomes)


def check(model, run):
    ref = read(SPAN, "nvfp4-timing-final")
    if run["worker"] != OBSERVER or any(run[k] != ref[k] for k in ("files", "gpu")):
        raise ValueError("different device, checkpoint or probe")
    a, b = [verify(model, run, held) for held in (False, True)]
    print("first tokens outside observed successful sets", [x+y for x, y in zip(a, b)])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    run = read(TILED/"flow", "run")
    check(args.model, run)
    isolate(run, read(TILED/"flow", "routes"))
