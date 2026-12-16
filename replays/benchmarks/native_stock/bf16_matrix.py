"""Sweep active widths and real prompt lengths in one four-slot deployment."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from client_burst import service, streamed
from corpus_likelihood import passages
from staggered_panel import identity, schedule_digest


def panel(model):
    prompts = {}
    for _, _, length, ids, _ in passages(model):
        prompts.setdefault(length, []).append(ids)
    result = []
    for repeat in range(3):
        for turn in range(4):
            width = 1 + (turn + repeat) % 4
            for j in range(4):
                length = (64, 256, 512, 768)[(j + turn + repeat) % 4]
                group = prompts[length]
                result.append([(group[(repeat*width+i) % len(group)], 64) for i in range(width)])
    return result


def run(model, output, binary):
    cases = panel(model)
    report = dict(identity(model), schedule=schedule_digest(cases),
                  engine="muxrt" if binary else "vllm", trials=[])
    with TemporaryDirectory() as tmp, service(model, binary, Path(tmp), report) as proc:
        key = 0
        for i, case in enumerate([cases[j] for j in (0, 4, 8, 12)] + cases):
            rows = streamed(proc, model, case, key)
            key += len(case)
            if i >= 4:
                report["trials"].append(rows)
    output.write_text(json.dumps(report)+"\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path)
    run(**vars(parser.parse_args()))
