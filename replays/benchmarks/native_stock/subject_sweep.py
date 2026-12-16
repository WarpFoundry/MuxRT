"""Freeze and replay MMLU-Pro subjects outside the original six-subject panel."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from channel_panel import SUBJECTS, prepare
from client_burst import service, streamed
from staggered_panel import identity, schedule_digest
from warehouse import PROFILE

HELD = ("biology", "chemistry", "computer science", "engineering",
        "health", "law", "other", "physics")
SOURCE = "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"
ORDERS = (("vllm", "muxrt"), ("muxrt", "vllm"))


def panel(data, model, prefix=False):
    if set(HELD).intersection(SUBJECTS) or sha256(data.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("subject overlap or different data")
    result = prepare(data, model, PROFILE, prefill=prefix, subjects=HELD)
    rows = result.pop("rows")
    if (len({row["id"] for row in rows}) != 512 or len({tuple(row["tokens"]) for row in rows}) != 512
            or len(rows) != 512):
        raise ValueError("missing or repeated items")
    # Interleave the eight subjects, keeping each input unchanged at both widths.
    rows = [rows[64*j+i] for i in range(64) for j in range(len(HELD))]
    cases = [(row.pop("tokens"), 1) for row in rows]
    if any(row["answer"] not in "ABCDEFGHIJ"[:row["choices"]] for row in rows):
        raise ValueError("invalid answer")
    return dict(result, rows=rows, schedule=schedule_digest(cases),
                profile=sha256(PROFILE.read_bytes()).hexdigest()), cases


def capture(model, cases, binary, widths, output):
    report = dict(identity(model), schedule=schedule_digest(cases),
                  engine="muxrt" if binary else "vllm", widths=widths, trials={})
    with TemporaryDirectory() as tmp, service(model, binary, Path(tmp), report, fixed_tokens=1) as proc:
        key = 0
        for width in widths:
            streamed(proc, model, cases[:width], key)
            key += width
            trials = []
            for i in range(0, len(cases), width):
                trials.append(streamed(proc, model, cases[i:i+width], key))
                key += width
            report["trials"][width] = trials
    output.write_text(json.dumps(report, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("data", "model", "folder"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--prefix", action="store_true", help="use the original channel panel answer lead-in")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--binary", type=Path)
    mode.add_argument("--candidate", type=Path, help="single quality replay of an alternative worker")
    mode.add_argument("--profile", type=Path, help="replay the installed striped 256-token profile")
    args = parser.parse_args()
    receipt, cases = panel(args.data, args.model, args.prefix)
    if args.prefix:
        plain = json.loads((args.folder.parent/"labels.json").read_text())
        if dict(plain, schedule=receipt["schedule"]) != receipt:
            raise ValueError("question IDs, choices or answers changed")
    labels = args.folder/"labels.json"
    if args.freeze:
        with labels.open("x") as f:
            json.dump(receipt, f, separators=(",", ":"))
            f.write("\n")
    else:
        if receipt != json.loads(labels.read_text()):
            raise ValueError("frozen panel changed")
        if args.candidate or args.profile:
            dest = "profile.json" if args.profile else "candidate.json"
            capture(args.model, cases, args.candidate or args.profile, [1, 4], args.folder/dest)
            raise SystemExit(0)
        for pair, order in enumerate(ORDERS):
            for engine in order:
                print(pair, engine, flush=True)
                dest = args.folder/f"{pair}-{engine}.json"
                capture(args.model, cases, args.binary if engine == "muxrt" else None,
                        [1, 4] if pair == 0 else [4, 1], dest)
