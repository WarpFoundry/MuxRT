"""Compare short BF16 prefill with and without the optional down projection."""
import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from client_burst import burst, service
from staggered_panel import four_panel, identity

SIZES = (16, 31, 32, 48, 64, 65, 96, 128, 129, 256)
ORDER = ("stock", "tile", "tile", "stock")


def capture(model, stock, tile):
    panel = four_panel(model, 408024)

    def group(i, n):
        ids = panel[i % len(panel)][i % 4][0]
        return [((ids * (1 + n // len(ids)))[:n], 1)]

    report = dict(identity(model), runs=[])
    for engine in ORDER:
        run = dict(engine=engine, rows=[])
        binary = stock if engine == "stock" else tile
        with TemporaryDirectory() as tmp, service(model, binary, Path(tmp), run) as proc:
            for i, n in enumerate(SIZES):
                burst(proc, model, group(i, n), 1, i)
            for i in range(10):
                count = 1 if i < 9 else 32
                for j, n in enumerate(SIZES):
                    r = burst(proc, model, group(i+j, n), count, 100+i*len(SIZES)+j)
                    run["rows"].append(dict(n=n, **r))
            for j, n in enumerate((32, 63, 96, 127, 128)):
                pair = group(j, n//2) + group(j+1, n-n//2)
                r = burst(proc, model, pair, 16, 1000+2*j)
                run["rows"].append(dict(n=n, **r))
        report["runs"].append(run)
        print(engine, run["worker"], flush=True)
    return report


def audit(report):
    runs = report["runs"]
    if tuple(r["engine"] for r in runs) != ORDER:
        raise ValueError("unexpected service order")
    expected = [(n, 1, count) for count in [1]*9+[32] for n in SIZES]
    expected += [(n, 2, 16) for n in (32, 63, 96, 127, 128)]
    workers = {}
    reference = runs[0]
    for run in runs:
        if workers.setdefault(run["engine"], run["worker"]) != run["worker"]:
            raise ValueError("worker changed within a configuration")
        if run["bf16_reduction"] != "full" or any(
                run[k] != reference[k] for k in ("sessions", "context", "layout", "version")):
            raise ValueError("deployment changed")
        for (n, width, count), row, base in zip(expected, run["rows"], reference["rows"], strict=True):
            if row["n"] != n or row["ns"] <= 0 or [len(x) for x in row["tokens"]] != [count]*width:
                raise ValueError("invalid reply")
            if row["tokens"] != base["tokens"]:
                raise ValueError(f"token mismatch at {n} tokens")
    if len(set(workers.values())) != 2:
        raise ValueError("expected two distinct workers")
    for n in SIZES:
        values = [median(row["ns"] for row in run["rows"][:9*len(SIZES)] if row["n"] == n)
                  for run in runs]
        print(n, *(round(v/1e6, 3) for v in values),
              *(round(100*(1-values[b]/values[a]), 2) for a, b in ((0, 1), (3, 2))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--stock", type=Path)
    parser.add_argument("--tile", type=Path)
    args = parser.parse_args()
    if args.model:
        if not args.stock or not args.tile:
            parser.error("capture needs both executables")
        result = capture(args.model, args.stock, args.tile)
        args.output.write_text(json.dumps(result) + "\n")
    audit(json.loads(args.output.read_text()))
