"""Exercise final BF16 projections with changing span boundaries at fixed total rows."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_client_burst import verify
from client_burst import burst, service
from corpus_likelihood import passages
from staggered_panel import identity, schedule_digest


def spans(model):
    documents = [ids for _, _, n, ids, _ in passages(model) if n == 768]
    # Repeat a shape on new inputs and move the boundary across the same
    # total. The first encounter can use the reference for qualification.
    lengths = [(255,), (256,), (257,), (768,), (129, 126), (129, 127),
               (127, 129), (513, 255), (255, 513), (767, 769), (768, 768)]
    for i in range(len(documents)):
        for shape in lengths:
            case = []
            for j, n in enumerate(shape):
                ids = documents[(i+j) % len(documents)]
                case.append(((ids + ids)[:n], 8))
            yield case


def collect(model, binary, cases, expected):
    report = dict(expected, engine="muxrt", trials=[])
    with TemporaryDirectory() as tmp, service(model, binary, Path(tmp), report) as proc:
        key = 0
        for case in cases:
            report["trials"].append(burst(proc, model, case, 8, key))
            key += len(case)
    return report


def audit(reports, expected, cases):
    before, after = reports
    for report in reports:
        verify(report, expected, "muxrt", "bf16")
    if any(before[k] != after[k] for k in ("plugin", "layout", "version")):
        raise ValueError("changed deployment")
    if before["worker"] == after["worker"]:
        raise ValueError("expected distinct workers")
    count = 0
    for case, a, b in zip(cases, before["trials"], after["trials"], strict=True):
        if a["tokens"] != b["tokens"]:
            raise ValueError(("different continuations", [len(ids) for ids, _ in case]))
        for (_, n), tokens in zip(case, a["tokens"], strict=True):
            if len(tokens) != n:
                raise ValueError("incomplete output")
            count += 1
    return count


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binaries", type=Path, nargs=2)
    args = parser.parse_args()
    cases = list(spans(args.model))
    expected = dict(identity(args.model), schedule=schedule_digest(cases))
    if args.binaries:
        reports = [collect(args.model, binary, cases, expected) for binary in args.binaries]
        args.output.write_text(json.dumps(reports)+"\n")
    else:
        reports = json.loads(args.output.read_text())
    print(args.model.name, audit(reports, expected, cases), "unchanged sequences")
