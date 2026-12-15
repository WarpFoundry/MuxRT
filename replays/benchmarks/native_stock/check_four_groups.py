"""Validate isolated first-token controls independently of speed acceptance."""
from argparse import ArgumentParser
from pathlib import Path

from check_four import ROOT, SEED, DIGEST, read
from four_groups import boundaries
from staggered_panel import four_panel, identity, schedule_digest


def check(model):
    panel = four_panel(model, SEED)
    control = read(ROOT, "solo-vllm")
    native = read(ROOT, "solo-native")
    if schedule_digest(panel) != DIGEST or identity(model)["files"] != control["files"]:
        raise ValueError("different panel or model")
    expected = [(i, n, f) for i, n in boundaries() for f in (16, 9707)]
    arms = {}
    isolated = [native["trials"][2*i+1][0]["tokens"][0] for i, _, _ in expected]
    for name in ("control", "restricted", "repeat", "untuned"):
        run = read(ROOT/"stream", name)
        if (run["schedule"] != DIGEST or run["disable_stream_k"] != (name=="restricted")
                or run["autotune"] != (name!="untuned")
                or any(run[k] != control[k] for k in ("runtime", "gpu", "version", "cap", "files"))):
            raise ValueError("unexpected control configuration")
        tokens = []
        for (index, total, filler), row in zip(expected, run["trials"], strict=True):
            n = len(panel[index//2][3][0])
            if ((row["index"], row["total"], row["filler"]) != (index, total, filler)
                    or row["steps"] != [[n, total-n]]):
                raise ValueError("changed inputs or split dispatch")
            tokens.append(row["token"])
        arms[name] = tokens
        print(name, "different from isolated MuxRT", sum(a != b for a, b in zip(tokens, isolated)),
              "different across filler IDs", sum(a != b for a, b in zip(tokens[::2], tokens[1::2])))
    if arms["control"] != arms["repeat"] or arms["restricted"] != arms["untuned"]:
        raise ValueError("inconsistent controls")
    if arms["control"] == arms["restricted"] or arms["restricted"] != isolated:
        raise ValueError("observed Stream-K sensitivity did not reproduce")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    check(parser.parse_args().model)
