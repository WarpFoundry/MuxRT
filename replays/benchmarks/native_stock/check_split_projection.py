"""Check native one-token latency on the two BF16 terminal projection paths."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median

SHAPES = [[511], [512], [895], [1023], [143, 144], [144, 144],
          [463, 607], [751, 895], [1023, 1023]]


def check(runs):
    a, b, c, d = [r["worker"] for r in runs]
    if a != d or b != c or a == b:
        raise ValueError("expected two builds in opposite orders")
    control = None
    for run in runs:
        if (run["layout"] != "projection-cache-36" or run["bf16_reduction"] != "full"
                or run["plugin"] != runs[0]["plugin"] or len(run["trials"]) != 7):
            raise ValueError("unexpected layout, precision, plugin or trial count")
        for trial in run["trials"]:
            ids = []
            for expected, (shape, tokens, us) in zip(SHAPES, trial, strict=True):
                if shape != expected or len(tokens) != len(shape) or us <= 0:
                    raise ValueError("invalid result")
                ids.extend(tokens)
            if control is not None and ids != control:
                raise ValueError("token drift")
            control = ids
    for i, shape in enumerate(SHAPES):
        first = [r["trials"][0][i][2] for r in runs]
        warm = [median(t[i][2] for t in r["trials"][1:]) for r in runs]
        print("+".join(map(str, shape)), "initial", *first, "warm", *warm,
              "reduction %", *(round(100*(1-warm[j]/warm[k]), 3) for k,j in ((0,1),(3,2))))
    for width in (1, 2):
        selected = [i for i, s in enumerate(SHAPES)
                    if len(s) == width and sum(s) >= (512 if width == 1 else 288)]
        for phase in ("initial", "warm"):
            values = [median(sum(t[i][2] for i in selected)
                             for t in (r["trials"][:1] if phase == "initial" else r["trials"][1:]))
                      for r in runs]
            print(width, phase, *values, "reduction %",
                  *(round(100*(1-values[j]/values[k]), 3) for k,j in ((0,1),(3,2))))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    check(json.loads(parser.parse_args().report.read_text()))
