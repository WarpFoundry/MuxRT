"""Compare end-to-end throughput and token parity on a batch-one frozen panel."""

import argparse
import gzip
import json
from pathlib import Path


def read(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def compare(reference, replay):
    original, current = read(reference), read(replay)
    tokens = 0
    for old, new in zip(original, current, strict=True):
        for key in ("id", "repeat", "input_ids"):
            assert old[key] == new[key], (key, old["id"], old["repeat"])
        (expected,) = old["token_ids"]
        assert new["token_ids"] == expected, (old["id"], old["repeat"])
        tokens += len(expected)
    assert original
    return dict(
        exact=len(original),
        distinct_prompts=len({row["id"] for row in original}),
        output_tokens=tokens,
        reference_request_tok_s=tokens / sum(row["elapsed_s"] for row in original),
        request_tok_s=tokens / sum(row["elapsed_s"] for row in current),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.replay), indent=2))
