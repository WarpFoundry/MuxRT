"""Run short arithmetic and repeated long inventory shapes via the shared BF16 client."""
from argparse import ArgumentParser
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from client_burst import service, streamed
from sequence_panel import prepare
from staggered_panel import identity, schedule_digest


def questions(model, profile, seed):
    rows = prepare(model, profile, seed=seed)["rows"]
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    template = json.loads(profile.read_text())
    rng = Random(seed+1)
    for i in range(24):
        size = (24, 48, 72)[i % 3]
        for j in range(4):
            values = rng.sample(range(100, 1000), size)
            query = rng.randrange(size)
            body = "".join(f"Box {k:02}: {v}\n" for k, v in enumerate(values))
            text = (f"Here is an inventory.\n{body}How many items are in Box {query:02}? "
                    "Return only the number.")
            ids = tokenizer.encode(template["prefix"]+text+template["suffix"],
                                   add_special_tokens=False).ids
            if not 256 <= len(ids) <= 960:
                raise ValueError("unexpected inventory length")
            rows.append(dict(id=f"inventory/{size}/{i}/{j}", answer=str(values[query]), tokens=ids))
    if len({tuple(r["tokens"]) for r in rows}) != len(rows):
        raise ValueError("duplicate prompt")
    cases = [[(r["tokens"], 64) for r in rows[i:i+4]] for i in range(0, len(rows), 4)]
    return rows, cases


def run(model, profile, seed, output, binary):
    _, cases = questions(model, profile, seed)
    report = dict(identity(model), seed=seed, schedule=schedule_digest(cases),
                  engine="muxrt" if binary else "vllm", trials=[])
    with TemporaryDirectory() as tmp, service(model, binary, Path(tmp), report) as proc:
        for i, case in enumerate([cases[0]]+cases):
            rows = streamed(proc, model, case, i*4)
            if i:
                report["trials"].append(rows)
    output.write_text(json.dumps(report)+"\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=408024)
    parser.add_argument("--binary", type=Path)
    run(**vars(parser.parse_args()))
