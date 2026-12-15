"""Audit the Linux load replay without a GPU or model files."""
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys


def verify(report):
    if set(report) != {"Qwen3-4B", "Qwen2.5-Omni-3B"}:
        raise ValueError("expected both models")
    arms = ["old", "new"]
    states = ["discard", "prefetch"]
    for model, run in report.items():
        rows = run["rows"]
        keys = [(r["pair"], r["arm"], r["state"]) for r in rows]
        if sorted(keys) != sorted(product(range(3), arms, states)):
            raise ValueError(f"{model} incomplete pairs")
        if len({run["workers"][arm] for arm in arms}) != 2:
            raise ValueError("expected distinct workers")
        tokens = rows[0]["tokens"]
        for row in rows:
            if not tokens or row["tokens"] != tokens:
                raise ValueError(f"{model} inconsistent output")
            for field in ("used_bytes", "high_water_bytes", "peak_mib"):
                if row["receipt"][field] != rows[0]["receipt"][field]:
                    raise ValueError(f"{model} changed {field}")
            if row["seconds"]["load"] <= 0:
                raise ValueError("invalid duration")
            disk = row["read_bytes"]
            if row["state"] == "prefetch" and disk != 0:
                raise ValueError(f"{model} prefetch still read from disk")
            if row["state"] == "discard" and disk < 7 * 2**30:
                raise ValueError(f"{model} insufficient disk reads")
        for state in states:
            group = [r for r in rows if r["state"] == state]
            old, new = [median(r["seconds"]["load"] for r in group if r["arm"] == arm)
                        for arm in arms]
            print(model, state, f"{old:.3f} s -> {new:.3f} s ({new/old-1:+.1%})")


if __name__ == "__main__":
    verify(json.loads(Path(sys.argv[1]).read_text()))
