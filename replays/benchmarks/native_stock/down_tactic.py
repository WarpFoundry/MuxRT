"""Copy one tuning cache and change only the 256-row projection choice."""
from argparse import ArgumentParser
import ast
from hashlib import sha256
import json
from pathlib import Path
import shutil


def prepare(source, destination, output):
    # Use a new root. Never edit the installed cache or an existing trial.
    destination.mkdir()
    target = destination/"v2"/source.name
    shutil.copytree(source, target)
    records = {}
    width, alternative = (2048, 8) if output else (4864, 12)
    for path in sorted((target/"entries").glob("*.json")):
        data = json.loads(path.read_text())
        op, runner, dims, _ = ast.literal_eval(data["key"])
        if (op, runner) != ("fp4_gemm", "CutlassFp4GemmRunner"):
            continue
        if dims[0][0] in (256, 512) and dims[:2] == ((dims[0][0], width), (width, 2560)):
            if dims[0][0] in records:
                raise ValueError("ambiguous cache entry")
            records[dims[0][0]] = path, data
    path, data = records[256]
    if data["tactic"] != 19 or records[512][1]["tactic"] != alternative:
        raise ValueError("unexpected tuning cache")
    before = sha256(path.read_bytes()).hexdigest()
    data["tactic"] = alternative
    path.write_text(json.dumps(data, indent=2, sort_keys=True)+"\n")
    return dict(entry=path.name, before=before, after=sha256(path.read_bytes()).hexdigest(),
                key=data["key"], original=19, alternative=alternative)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--output-projection", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.destination, args.output_projection), indent=2))
