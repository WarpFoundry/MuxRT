"""Check a six-plan disk preparation and both service replays offline."""
import json
from pathlib import Path
import sys


def check(directory, baseline):
    def read(name):
        return json.loads((directory / name).read_text())

    ref = json.loads(baseline.read_text())
    runs = read("preparation.json")
    frozen = read("resolved-time.json")
    plans = [r["plan"] for r in runs["first"]["rows"]]
    if len(plans) != 6 or {p.split("@")[0] for p in plans} != set(ref["workers"]):
        raise ValueError("expected one plan for each reference worker")
    for name, item in [("first", runs["first"]), ("repeat", runs["repeat"]), ("resolved", frozen)]:
        before = "local" if name == "first" else "installed"
        expected = [dict(plan=p, before=before, after="installed") for p in plans]
        if item["rows"] != expected:
            raise ValueError(f"unexpected preparation receipt for {name}")
    print("prepare seconds", runs["first"]["seconds"], runs["repeat"]["seconds"], frozen["prepare_seconds"])
    normal = read("rotation.json")
    cases = [(False, normal), (True, read("resolved.json")),
             (True, read("fixed-input.json")), (False, read("live-input.json"))]
    for resolved, run in cases:
        if run["resolved"] != resolved or run["binary_sha256"] != normal["binary_sha256"]:
            raise ValueError("wrong catalog mode or binary")
        for key in ("workers", "initial", "retired", "grants_mib"):
            if run[key] != ref[key]:
                raise ValueError(f"changed {key}")
        if len(run["rows"]) != 12 or len(ref["rows"]) != 12:
            raise ValueError("incomplete rotation")
        for row, expected in zip(run["rows"], ref["rows"]):
            for key in ("model", "state", "output"):
                if row[key] != expected[key]:
                    raise ValueError(f"changed {key} for {row['model']}")
        if "ready_read_bytes" in run:
            print("read bytes through startup", run["ready_read_bytes"],
                  "first Omni", run["rows"][5]["read_bytes"])
        print("resolved", resolved, "ready seconds", run["ready_seconds"],
              "Omni seconds", run["rows"][5]["seconds"])


if __name__ == "__main__":
    check(*(Path(arg) for arg in sys.argv[1:]))
