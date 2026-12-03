"""Recheck the paired decode and request measurements for whole optimized releases."""

import argparse
from pathlib import Path
import json

from tests.benchmarks.dspark.decode_report import load, paired, throughput, trace_bytes


def rates(trials):
    rows = trials.values()
    return dict(
        decode_tok_s=throughput(rows),
        request_tok_s=sum(row["decode_tokens"] + 1 for row in rows)
        / sum(row["elapsed_s"] for row in rows),
    )


def main():
    root = Path(__file__).resolve().parents[3]
    directory = root / "tests/evidence/stage-composition/whole-release"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=directory)
    args = parser.parse_args()
    history = json.loads((directory.parent / "summary.json").read_text())["panels"]
    references = {name: root / row["reference"] for name, row in history.items()}
    references["08b-long"] = directory / "reference-08b-long.jsonl.gz"
    summary = {}
    for name, reference in sorted(references.items()):
        old = load(reference)
        path = args.runs / f"{name}.jsonl.gz"
        rows = [json.loads(line) for line in trace_bytes(path).splitlines()]
        # The service client records a single sequence; the historical report
        # accepts a batch dimension, including for batch one.
        for row in rows:
            row["token_ids"] = [row["token_ids"]]
        current = load(path, raw="\n".join(map(json.dumps, rows)).encode())
        comparison = paired(old, current)
        assert comparison["exact_requests"] == len(old), name
        summary[name] = dict(
            reference=str(reference.relative_to(root)),
            replay=path.name,
            prior=rates(old),
            current=rates(current),
            **comparison,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
