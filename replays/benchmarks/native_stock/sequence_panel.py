"""Seeded 64-token exact-answer tasks for exercising several decode steps."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

from tokenizers import Tokenizer


def prepare(model, profile, *, seed=7236):
    source = model/"tokenizer.json"
    tokenizer = Tokenizer.from_file(str(source))
    # Checkpoints may serialize fixed training batches. Measure the full unpadded prompt.
    tokenizer.no_padding()
    tokenizer.no_truncation()
    template = json.loads(profile.read_bytes())
    rng = random.Random(seed)
    rows = []
    for i in range(8):
        digits = "".join(str(rng.randrange(10)) for _ in range(24))
        start = rng.randrange(100, 800)
        numbers = [rng.randrange(10, 100) for _ in range(8)]
        left, right = rng.randrange(10000, 99000), rng.randrange(10000, 99000)
        tasks = [
            ("copy", f"Copy these digits exactly, including any leading zeroes.\n{digits}", digits),
            ("count", f"List the ten consecutive integers starting at {start}, separated by commas.",
             ",".join(map(str, range(start, start+10)))),
            ("sort", f"Sort these numbers from smallest to largest, separated by commas.\n{numbers}",
             ",".join(map(str, sorted(numbers)))),
            ("add", f"Calculate {left} + {right}. Write the answer in digits.", str(left+right)),
        ]
        for task, text, answer in tasks:
            prompt = template["prefix"]+text+"\nReturn only the answer."+template["suffix"]
            rows.append(dict(id=f"{task}/{i}", answer=answer,
                             tokens=tokenizer.encode(prompt, add_special_tokens=False).ids))
    return dict(tokenizer=sha256(source.read_bytes()).hexdigest(), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("profile",type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.model, args.profile)))
