"""Bind a diagnostic 320-token run to its AOT model and private projection cache."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from check_projection_shapes import DATA
from nvfp4_profile import profile

ENV = "v2/f83631c85a9f5786"


def entries(folder):
    return {f.name: sha256(f.read_bytes()).hexdigest() for f in (folder/ENV/"entries").glob("*.json")}


def verify(original, changed):
    expected = original.copy()
    for directory in (DATA, DATA/"output"):
        edit = json.loads((directory/"change.json").read_text())
        if expected[edit["entry"]] != edit["before"]:
            raise ValueError("different starting projection")
        expected[edit["entry"]] = edit["after"]
    if len(original) != 64 or expected != changed:
        raise ValueError("unexpected projection cache edits")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("original", "private", "aot", "log", "run"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    before, after = entries(args.original), entries(args.private)
    verify(before, after)
    log = args.log.read_text()
    for line in (f"env_dir='{args.private/ENV}'", "Preloaded 64/64 managed cache entries"):
        if log.count(line) != 1:
            raise ValueError("missing private cache receipt")
    print(json.dumps(dict(original=before, changed=after,
                          profile=profile(args.log, args.aot, args.run)), sort_keys=True))
