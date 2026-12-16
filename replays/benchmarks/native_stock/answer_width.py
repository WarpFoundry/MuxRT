"""Compare unforced inventory answers with one and four active rows in the same deployment."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from client_burst import service, streamed
from staggered_panel import identity, schedule_digest
from terminal_answers import prefixes


def inventory(model, profile):
    return [(ids, len(target)) for _, group, _, ids, target in prefixes(model, profile)
            if group == "inventory"]


def run(model, profile, output, binary):
    cases = inventory(model, profile)
    if len(cases) % 4 or any(n != 4 for _, n in cases):
        raise ValueError("expected three digits followed by a stop token")
    report = dict(identity(model), schedule=schedule_digest(cases),
                  engine="muxrt" if binary else "vllm", tokens={})
    with TemporaryDirectory() as tmp, service(model, binary, Path(tmp), report, fixed_tokens=4) as proc:
        key = 0
        for width in (1, 4):
            outputs = []
            for i in range(0, len(cases), width):
                rows = streamed(proc, model, cases[i:i+width], key)
                outputs.extend(row["tokens"] for row in rows)
                key += width
            report["tokens"][width] = outputs
    output.write_text(json.dumps(report)+"\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path)
    run(**vars(parser.parse_args()))
