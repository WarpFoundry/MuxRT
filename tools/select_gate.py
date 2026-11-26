"""Select the shortest rendered example in every ordinary domain and agent source for early feedback."""

import argparse
import json
from pathlib import Path


def select(source, key, paired):
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    out = []
    for group in sorted({r[key] for r in rows}):
        chosen = min(
            (r for r in rows if r[key] == group),
            key=lambda r: (len(r["input_ids"]), r["id"]),
        )
        if paired:
            out.extend(
                r
                for r in rows
                if r["source"] == group
                and r["episode_id"] == chosen["episode_id"]
                and r["event_id"] == chosen["event_id"]
            )
        else:
            out.append(chosen)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("flat", type=Path)
    p.add_argument("agent", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--paired", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    for path, field, bank in [(a.flat, "domain", "flat"), (a.agent, "source", "agent")]:
        rows = select(path, field, a.paired and bank == "agent")
        (a.out / (bank + ".jsonl")).write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
