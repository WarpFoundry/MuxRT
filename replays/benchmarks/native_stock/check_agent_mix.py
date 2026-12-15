"""Check the paired four-model traces offline and print comparable metrics."""
import gzip
import json
from math import ceil, isclose
from pathlib import Path
import sys


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as stream:
        return json.load(stream)


def check(panel, expected=None):
    results, values = {}, {}
    for row in panel["rows"]:
        role, due = row["role"], row["due_ms"]
        key = (role, due)
        if key in results or row["sent_ms"] < due or row["finish_ms"] < row["sent_ms"]:
            raise ValueError(f"duplicate or mistimed request {key}")
        results[key] = row["result"]
        latency = row["finish_ms"] - due
        if not isclose(latency, row["latency_ms"]):
            raise ValueError(f"wrong latency {key}")
        values.setdefault(role, []).append(latency)
    if expected is not None and results != expected:
        raise ValueError("arrival or validated output mismatch")
    seconds = max(r["finish_ms"] for r in panel["rows"]) / 1000
    if not isclose(seconds, panel["seconds"]) or not isclose(len(results)/seconds, panel["requests_s"]):
        raise ValueError("wrong completion rate")
    print(panel["mode"], f"{seconds:.3f}s {len(results)/seconds:.3f} req/s", end="")
    for role in ("speech", "decision", "chat", "image"):
        series = sorted(values[role])
        stats = panel["stats"][role]
        if len(series) != stats["count"]:
            raise ValueError(f"wrong count for {role}")
        for percentile in (50, 99):
            value = series[ceil(len(series)*percentile/100)-1]
            if not isclose(value, stats[f"p{percentile}_ms"]):
                raise ValueError(f"wrong percentile for {role}")
        print(f" {role}={value:.1f}", end="")
    print()
    return results


def compare(control, shared):
    if not control["independent"] or shared["independent"]:
        raise ValueError("expected independent then shared")
    for field in ("cycles", "stress", "workers", "binary_sha256", "priority"):
        if control[field] != shared[field]:
            raise ValueError(f"mismatched {field}")
    baseline, = control["panels"]
    if baseline["mode"] != "equal" or not shared["panels"]:
        raise ValueError("missing comparison")
    expected = check(baseline)
    speech = 20 if control["stress"] else 2
    for cycle in range(control["cycles"]):
        for role, count in dict(speech=speech, decision=10, chat=2, image=1).items():
            if sum(r == role and due//6000 == cycle for r, due in expected) != count:
                raise ValueError(f"incomplete cycle {cycle} for {role}")
    if len(expected) != control["cycles"]*(13+speech):
        raise ValueError("unexpected arrivals")
    for panel in shared["panels"]:
        check(panel, expected)


if __name__ == "__main__":
    compare(*(read(Path(name)) for name in sys.argv[1:]))
