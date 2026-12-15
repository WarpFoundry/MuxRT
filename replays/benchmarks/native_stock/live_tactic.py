"""Switch only the 768-row down projection to the same tile without Stream-K."""
from argparse import ArgumentParser
import ast
from hashlib import sha256
import json
from pathlib import Path
import shutil


def copy_cache(source, destination):
    destination.mkdir()
    folder = destination/"v2"/source.name
    shutil.copytree(source, folder)
    matches = []
    files = sorted((folder/"entries").glob("*.json"))
    for path in files:
        entry = json.loads(path.read_bytes())
        op, runner, dims, _ = ast.literal_eval(entry["key"])
        if (op == "fp4_gemm" and runner == "CutlassFp4GemmRunner"
                and dims[:2] == ((768, 4864), (4864, 2560))):
            matches.append((path, entry))
    (path, entry), = matches
    if entry["tactic"] != 19:
        raise ValueError("unexpected installed tactic")
    before = sha256(path.read_bytes()).hexdigest()
    entry["tactic"] = 17
    path.write_text(json.dumps(entry, indent=2, sort_keys=True)+"\n")
    return dict(count=len(files), key=entry["key"], before=before, after=sha256(path.read_bytes()).hexdigest(),
                original=19, replacement=17)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(copy_cache(args.source, args.destination)))
