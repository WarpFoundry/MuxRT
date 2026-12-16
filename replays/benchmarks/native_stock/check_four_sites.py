"""Audit projection-specific cache replacements against the two controlled runs."""
from argparse import ArgumentParser
from pathlib import Path

from check_four import ROOT, read
from check_four_groups import check
from four_sites import SITES

DATA = ROOT/"stream"


def audit():
    baseline, reference = (read(DATA, name) for name in ("restricted", "control"))
    changes = {}
    for arm, widths in SITES.items():
        run = read(DATA/"sites", arm)
        if any(run[k] != v for k, v in reference.items() if k != "trials"):
            raise ValueError("changed engine configuration")
        changes[arm] = set()
        for m, k, n, old, new in run["swaps"]:
            if k not in widths or n != 2560 or old == new:
                raise ValueError("unexpected projection change")
            changes[arm].add((m, k, n, old, new))
        if not changes[arm] or len(changes[arm]) != len(run["swaps"]):
            raise ValueError("empty or duplicate changes")
        for source in (reference, baseline):
            for row, orig in zip(run["trials"], source["trials"], strict=True):
                if dict(row, token=orig["token"]) != orig:
                    raise ValueError("different prompt or dispatch")
        diffs = [sum(x != y for x, y in zip(run["trials"], source["trials"], strict=True))
                 for source in (baseline, reference)]
        print(arm, len(changes[arm]), "swaps, differences vs restricted and tuned", diffs)
        if diffs[int(arm != "attention")]:
            raise ValueError("projection effect did not reproduce")
    if changes["both"] != changes["attention"] | changes["down"]:
        raise ValueError("combined replacement differs")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    check(parser.parse_args().model)
    audit()
