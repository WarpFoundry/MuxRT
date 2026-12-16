"""Compare repeated inputs across active widths against prior candidate outputs."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from bf16_matrix import panel
from check_bf16_matrix import cells
from check_client_burst import read, verify
from staggered_panel import identity, schedule_digest


def consistent(cases, before, after):
    known = defaultdict(set)
    current = {}
    changed = 0
    for case, old, new in zip(cases, before, after, strict=True):
        for (ids, _), a, b in zip(case, old, new, strict=True):
            key = tuple(ids)
            known[key].add(tuple(a["tokens"]))
            if current.setdefault(key, b["tokens"]) != b["tokens"]:
                raise ValueError("different continuations for one input")
            changed += a["tokens"] != b["tokens"]
    if any(tuple(current[k]) not in previous for k, previous in known.items()):
        raise ValueError("new continuation outside the previous set")
    return len(current), changed


def compare(root, model):
    cases = panel(model)
    expected = dict(identity(model), schedule=schedule_digest(cases))
    before, after = [read(root/folder, model.name+"-muxrt") for folder in ("opening", "stable")]
    for run in (before, after):
        verify(run, expected, "muxrt", "bf16")
    if any(before[k] != after[k] for k in ("version", "plugin", "layout")):
        raise ValueError("changed host version, plugin or resident layout")
    old, new = [cells(cases, run["trials"]) for run in (before, after)]
    unique, changed = consistent(cases, before["trials"], after["trials"])
    print(model.name, after["worker"], unique, "stable prompts,", changed, "changed responses")
    for key, (rates, *_) in new.items():
        print(*key, *(f"{100*(a/b-1):+.1f}%" for a, b in zip(rates[:2], old[key][0][:2])))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("models", type=Path, nargs="+")
    args = parser.parse_args()
    for model in args.models:
        compare(args.root, model)
