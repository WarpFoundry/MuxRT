"""Check full-window scratch reuse against the previous dedicated allocations."""
from argparse import ArgumentParser
import json
from pathlib import Path

from check_rotary_table import TABLE, WORKER, compare, read

DATA = TABLE/"stage"
CURRENT = "12e26bf97ee8f988ac62d2b841b8ca95ef8a072cb4cca2c0a6dbd1285c0597b1"
GRANTS = {"bf16": 11160, "nvfp4": 5589}
SIZES = [(1,), (1, 1), (2,), (127,), (128,), (1024, 1), (1, 1024),
         (511,), (512,), (1024,), (143, 144), (144, 144), (1023, 1024), (1024, 1024)]


def inputs(tokenizer):
    for sizes in SIZES:
        yield [[1+(j+101*i)%257 for j in range(n)] for i, n in enumerate(sizes)]


def check(mode, model):
    results = read(DATA, mode+"-boundaries")
    baseline = read(TABLE, mode+"-timing-final")
    if any(results[key] != baseline[key] for key in ("files", "gpu")):
        raise ValueError("different GPU or weights")
    expected = None
    for name, binary in (("previous", WORKER), ("current", CURRENT)):
        arm = results[name]
        if arm["worker"] != binary or arm["layout"] != baseline["layout"] or len(arm["trials"]) != 7:
            raise ValueError("different boundary trial")
        for rows in arm["trials"]:
            outputs = []
            for sizes, (seen, tokens, elapsed) in zip(SIZES, rows, strict=True):
                if tuple(seen) != sizes or len(tokens) != len(sizes) or elapsed <= 0:
                    raise ValueError("invalid boundary sample")
                outputs.append(tokens)
            if expected is None:
                expected = outputs
            if expected != outputs:
                raise ValueError("output changed across probes, warm calls or workers")
    print(mode, "unchanged boundary cases", len(SIZES))
    compare(mode, model, candidate=(DATA, CURRENT, GRANTS[mode]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=tuple(GRANTS))
    parser.add_argument("model", type=Path)
    parser.add_argument("--capture", nargs=3, type=Path, metavar=("PREVIOUS", "CURRENT", "OUTPUT"))
    args = parser.parse_args()
    if args.capture:
        from staggered_panel import identity
        from tail_replay import run
        previous, current, path = args.capture
        result = dict(identity(args.model), previous=run(args.model, previous, inputs),
                      current=run(args.model, current, inputs))
        path.write_text(json.dumps(result)+"\n")
    else:
        check(args.mode, args.model)
