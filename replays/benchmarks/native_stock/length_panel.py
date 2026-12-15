"""Stress independent causal boundaries using token prefixes from the chat fixture."""
from hashlib import sha256
from itertools import cycle, islice
import json
from pathlib import Path

from dual import fixture

LENGTHS = ((1, 95), (255, 8), (15, 512), (768, 16),
           (17, 959), (960, 32), (511, 513), (960, 960))


def prepare(tokenizer):
    rows = []
    for (key, ids, _), length in zip(fixture("native"), sum(LENGTHS, ()), strict=True):
        rows.append(dict(id=key, tokens=list(islice(cycle(ids), length))))
    return dict(tokenizer=tokenizer, rows=rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(sha256((args.model/"tokenizer.json").read_bytes()).hexdigest())))
