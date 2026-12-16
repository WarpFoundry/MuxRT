"""Audit mixed BF16 service windows and compare the three cache assignments."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path


def check(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as source:
        data = json.load(source)
    baseline = Path(__file__).resolve().parents[2]/"evidence/agent-mix/layout-contention/workload/replay.json.gz"
    with gzip.open(baseline, "rt") as source:
        if data["outputs"] != json.load(source)["outputs"]:
            raise ValueError("output digests differ from previous two-layout replay")
    large, small = "Qwen3-4B", "Qwen3-0.6B"
    expected = [("gate-cache-18", None), (None, "row-cache-28"), ("gate-cache-16", "row-cache-28")]
    if len(data["runs"]) != 6 or len(data["outputs"]) != 4:
        raise ValueError("incomplete replay")
    for i, run in enumerate(data["runs"]):
        case = min(i, 5-i)
        if (run["selected"] != dict(zip((large, small), expected[case], strict=True))
                or run["resolve_free_mib"] != (12500 if case == 2 else 12000)
                or run["run_free_mib"] != 12500 or run["tuned"] != (case != 0)):
            raise ValueError("wrong memory envelope or assignment")
        if len(run["times_us"]) != 3:
            raise ValueError("missing window")
        for window in run["times_us"]:
            if len(window) != 27 or any(len(row) != 3 or min(row) <= 0 for row in window):
                raise ValueError("invalid timing window")
    for name, part in [("all", slice(None)), (large, slice(3)), (small, slice(3, None))]:
        totals = []
        for i in range(3):
            rows = [row for run in (data["runs"][i], data["runs"][-1-i])
                    for window in run["times_us"] for row in window[part]]
            totals.append([sum(values) for values in zip(*rows, strict=True)])
        print(name, "mean ms", [[round(v/6000, 3) for v in row] for row in totals])
        for i in range(2):
            print("relative to", expected[i], "duration change %",
                  [round((a/b-1)*100, 2) for a, b in zip(totals[2], totals[i], strict=True)],
                  "throughput change %", round((totals[i][0]/totals[2][0]-1)*100, 2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    check(parser.parse_args().path)
