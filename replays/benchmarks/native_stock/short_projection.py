"""Compare short BF16 prefill with and without the optional CUDA projection tiles."""
import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from client_burst import burst, service
from staggered_panel import four_panel, identity

SIZES = (16, 31, 32, 48, 64, 65, 96, 128, 129, 256)
EXTENDED = tuple(sorted((*SIZES, 46, 92, 144, 160, 184, 192, 208, 224, 255, 257)))
ORDER = ("stock", "tile", "tile", "stock")


def capture(model, stock, tile, extended=False):
    sizes = EXTENDED if extended else SIZES
    panel = four_panel(model, 408024)

    def group(i, n):
        ids = panel[i % len(panel)][i % 4][0]
        return [((ids * (1 + n // len(ids)))[:n], 1)]

    report = dict(identity(model), extended=extended, runs=[])
    for engine in ORDER:
        run = dict(engine=engine, rows=[], first=[])
        binary = stock if engine == "stock" else tile
        with TemporaryDirectory() as tmp, service(model, binary, Path(tmp), run) as proc:
            for i, n in enumerate(sizes):
                run["first"].append(dict(n=n, **burst(proc, model, group(i, n), 1, i)))
            for i in range(10):
                count = 1 if i < 9 else 32
                for j, n in enumerate(sizes):
                    r = burst(proc, model, group(i+j, n), count, 100+i*len(sizes)+j)
                    run["rows"].append(dict(n=n, **r))
            for j, n in enumerate((32, 63, 96, 127, 128)):
                pair = group(j, n//2) + group(j+1, n-n//2)
                r = burst(proc, model, pair, 16, 1000+2*j)
                run["rows"].append(dict(n=n, **r))
        report["runs"].append(run)
        print(engine, run["worker"], flush=True)
    return report


def audit(report):
    sizes = EXTENDED if report.get("extended") else SIZES
    runs = report["runs"]
    if tuple(r["engine"] for r in runs) != ORDER:
        raise ValueError("unexpected service order")
    expected = [(n, 1, count) for count in [1]*9+[32] for n in sizes]
    expected += [(n, 2, 16) for n in (32, 63, 96, 127, 128)]
    first = [(n, 1, 1) for n in sizes] if "first" in runs[0] or report.get("extended") else []
    workers = {}
    reference = runs[0]
    for run in runs:
        if workers.setdefault(run["engine"], run["worker"]) != run["worker"]:
            raise ValueError("worker changed within a configuration")
        if run["bf16_reduction"] != "full" or any(
                run[k] != reference[k] for k in ("sessions", "context", "layout", "version")):
            raise ValueError("deployment changed")
        if run.get("plugin") != reference.get("plugin"):
            raise ValueError("different plugin settings")
        if len(run.get("first", [])) != len(first):
            raise ValueError("missing or unexpected first-use samples")
        for (n, width, count), row, base in zip(first+expected, run.get("first", [])+run["rows"],
                                                 reference.get("first", [])+reference["rows"], strict=True):
            if row["n"] != n or row["ns"] <= 0 or [len(x) for x in row["tokens"]] != [count]*width:
                raise ValueError("invalid reply")
            if row["tokens"] != base["tokens"]:
                raise ValueError(f"token mismatch at {n} tokens")
    if len(set(workers.values())) != 2:
        raise ValueError("expected two distinct workers")
    if first:
        totals = [sum(row["ns"] for row in run["first"] if 32 <= row["n"] <= 256) for run in runs]
        print("first-use sum ms", *(round(t/1e6, 3) for t in totals))
    for n in sizes:
        values = [median(row["ns"] for row in run["rows"][:9*len(sizes)] if row["n"] == n)
                  for run in runs]
        print(n, *(round(v/1e6, 3) for v in values),
              *(round(100*(1-values[b]/values[a]), 2) for a, b in ((0, 1), (3, 2))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--stock", type=Path)
    parser.add_argument("--tile", type=Path)
    parser.add_argument("--extended", action="store_true", help="include projection widths through 257 rows")
    args = parser.parse_args()
    if args.model:
        if not args.stock or not args.tile:
            parser.error("capture needs both executables")
        result = capture(args.model, args.stock, args.tile, args.extended)
        args.output.write_text(json.dumps(result) + "\n")
    data = json.loads(args.output.read_text())
    if args.extended and not data.get("extended"):
        parser.error("expected extended projection coverage")
    audit(data)
