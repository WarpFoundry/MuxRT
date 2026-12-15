"""Compare storage modes, activation results and fixed grants offline."""
import json
from pathlib import Path
import sys


def verify(directory, baseline):
    def load(name):
        return json.loads((directory / f"{name}.json").read_text())

    ref = json.loads(baseline.read_text())
    private, linked = load("copy"), load("storage")
    if private["mode"] != "copy" or private["links"] or private["linked_bytes"]:
        raise ValueError("copy mode contains references")
    if linked["mode"] != "reference" or linked["links"] != 11:
        raise ValueError("unexpected reference set")
    if abs(private["store_bytes"] - linked["store_bytes"] - linked["linked_bytes"]) > 2**20:
        raise ValueError("storage difference exceeds directory overhead")
    for key, before in [("first", "local"), ("repeat", "installed")]:
        rows = linked[key]["rows"]
        if rows != private[key]["rows"] or len(rows) != 6:
            raise ValueError("inconsistent plan preparation")
        if {row["plan"].split("@")[0] for row in rows} != set(ref["workers"]):
            raise ValueError("unexpected worker set")
        if any(r["before"] != before or r["after"] != "installed" for r in rows):
            raise ValueError("incorrect preparation transitions")
    binary = load("resolved")["binary_sha256"]
    for name in ("copy-service", "resolved", "live"):
        run = load(name)
        if run["resolved"] != (name != "live") or run["binary_sha256"] != binary:
            raise ValueError("unexpected launch configuration")
        for field in ("workers", "grants_mib", "initial", "retired"):
            if run[field] != ref[field]:
                raise ValueError(f"{name} changed {field}")
        if len(ref["rows"]) != 12 or len(run["rows"]) != 12:
            raise ValueError("missing replies")
        for row, expected in zip(run["rows"], ref["rows"]):
            for key in ("model", "output", "state"):
                if row[key] != expected[key]:
                    raise ValueError(f"{name} changed {key} for {row['model']}")
        print(name, "ready", run["ready_seconds"], "Omni", run["rows"][5]["seconds"])
    print("saved bytes", private["store_bytes"] - linked["store_bytes"])


if __name__ == "__main__":
    verify(*(Path(arg) for arg in sys.argv[1:]))
