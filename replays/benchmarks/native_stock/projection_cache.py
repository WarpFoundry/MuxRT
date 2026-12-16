"""Change only the selected layout and its residency grant on one imported worker."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from opening_width import trial
from staggered_panel import four_panel, identity, schedule_digest

GATE = "gate-cache-36"
FULL = "projection-cache-36"
ORDER = [GATE, FULL, FULL, GATE]
WIDTHS = [1, 2, 3, 4]
GROUPS = 5
COUNT = 32


def capture(binary, model):
    groups = four_panel(model, 408024)
    panel = [[(ids[:64], COUNT) for ids, _ in groups[i][:width]]
             for i in range(GROUPS+1) for width in WIDTHS]
    with TemporaryDirectory() as tmp:
        target = Path(tmp)/"model"
        subprocess.run([binary, "import", model, target, "--max-sessions", "4"],
                       check=True, stdout=subprocess.DEVNULL)
        catalog = json.loads(subprocess.check_output([binary, "resolve", target/"deploy.json"]))
        plan, = catalog["plans"]
        device, = plan["compute"]
        options = plan["options"]
        if options.get("muxrt_resident_layout") != FULL or options.get("bf16_reduction") != "full":
            raise ValueError("requires a full-reduction plan with the larger layout admitted")
        cuda = json.loads((target/"package/muxrt_model.json").read_text())["targets"]["cuda"]
        offers = cuda["worker_options"]["muxrt_resident_layouts"]
        sizes = {row["id"]: row["extra_mib"] for row in offers}
        base = plan["resident_mib"][device]-sizes[FULL]
        result = dict(identity(model), schedule=schedule_digest(panel), trials=[],
                      worker=sha256((target/"package/worker").read_bytes()).hexdigest(),
                      version=subprocess.check_output([binary, "--version"], text=True).strip())
        path = target/"control.json"
        for layout in ORDER:
            options["muxrt_resident_layout"] = layout
            size = base+sizes[layout]
            plan["resident_mib"][device] = size
            path.write_text(json.dumps(catalog))
            rows = trial(binary, model, path, panel)
            result["trials"].append(dict(layout=layout, mib=size, rows=rows))
            print(layout, size, flush=True)
        return result


def audit(report):
    runs = report["trials"]
    if [r["layout"] for r in runs] != ORDER:
        raise ValueError("incomplete run order")
    ref = None
    for run in runs:
        if run["mib"] != (14128 if run["layout"] == FULL else 11468):
            raise ValueError("unexpected four-session residency")
        ids = []
        for width, group in zip(WIDTHS*(GROUPS+1), run["rows"], strict=True):
            if len(group) != width:
                raise ValueError("batch width changed")
            for row in group:
                times = row["ns"]
                if (len(row["tokens"]) != COUNT or len(times) != COUNT or times[0] <= 0
                        or any(a >= b for a, b in zip(times, times[1:]))):
                    raise ValueError("invalid stream")
                ids.extend(row["tokens"])
        if ref is not None and ref != ids:
            raise ValueError("token drift across layouts")
        ref = ids
    for width in WIDTHS:
        rates = []
        for run in runs:
            # First group at each width warms the graph.
            batches = run["rows"][len(WIDTHS)+width-1::len(WIDTHS)]
            total, elapsed = 0, 0
            for group in batches:
                ready = max(row["ns"][0] for row in group)
                total += sum(t > ready for row in group for t in row["ns"])
                elapsed += max(row["ns"][-1] for row in group)-ready
            rates.append(total*1e9/elapsed)
        print(width, *(round(v, 2) for v in rates),
              *(round(100*(rates[b]/rates[a]-1), 2) for a, b in ((0,1),(3,2))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.binary:
        if not args.model:
            parser.error("capture requires --model")
        result = capture(args.binary, args.model)
        with gzip.open(args.output, "xt") as f:
            json.dump(result, f, separators=(",", ":"))
    with gzip.open(args.output, "rt") as f:
        audit(json.load(f))
