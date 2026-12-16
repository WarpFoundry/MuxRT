"""Toggle only the opening range on the same installed BF16 worker."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

from opening_width import trial
from staggered_panel import four_panel, identity, schedule_digest

LENGTHS = [2, 8, 16, 32, 48, 64, 80, 96, 112, 128, 129]
ORDER = [False, True, True, False]
REPEATS = 5


def capture(binary, model):
    cases = four_panel(model, 408024)
    panel = [[((ids*(1+n//len(ids)))[:n], 2) for ids, _ in cases[i]]
             for i in range(REPEATS) for n in LENGTHS]
    with TemporaryDirectory() as tmp:
        target = Path(tmp)/"model"
        subprocess.run([binary, "import", model, target, "--max-sessions", "4"],
                       check=True, stdout=subprocess.DEVNULL)
        catalog = json.loads(subprocess.check_output([binary, "resolve", target/"deploy.json"]))
        plan, = catalog["plans"]
        rule = plan.pop("open_batch_expand")
        if rule != {"generate": dict(pointer="/input_ids", min_items=2, max_items=128)}:
            raise ValueError("unexpected opening range")
        if plan["open_batch_limit"] != {"generate": 2} or plan["step_batch"]["generate"] != 4:
            raise ValueError("unexpected opening or resume width")
        result = dict(identity(model), rule=rule, order=ORDER, lengths=LENGTHS,
                      schedule=schedule_digest(panel), trials=[],
                      version=subprocess.check_output([binary, "--version"], text=True).strip(),
                      worker=sha256((target/"package/worker").read_bytes()).hexdigest())
        path = target/"control.json"
        for shared in ORDER:
            if shared:
                plan["open_batch_expand"] = rule
            else:
                plan.pop("open_batch_expand", None)
            path.write_text(json.dumps(catalog))
            result["trials"].append(trial(binary, model, path, panel))
            print("shared", shared, flush=True)
        return result


def audit(data):
    if data["order"] != ORDER or data["lengths"] != LENGTHS or len(data["trials"]) != 4:
        raise ValueError("unexpected test order")
    control = None
    for groups in data["trials"]:
        if len(groups) != len(LENGTHS)*REPEATS or any(len(group) != 4 for group in groups):
            raise ValueError("missing groups")
        tokens = [row["tokens"] for group in groups for row in group]
        if any(len(seq) != 2 for seq in tokens) or (control is not None and tokens != control):
            raise ValueError("generated IDs changed")
        for group in groups:
            for row in group:
                first, last = row["ns"]
                if not 0 < first < last:
                    raise ValueError("invalid stream")
        control = tokens
    for j, n in enumerate(LENGTHS):
        values = []
        for groups in data["trials"]:
            times = [[row["ns"][0]/1e6 for row in group] for group in groups[j::len(LENGTHS)]]
            values.append((median(map(max, times)), median(sum(t)/4 for t in times)))
        print(n, *(round(t, 3) for pair in values for t in pair))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.binary:
        if not args.model:
            parser.error("capture requires --model")
        args.output.write_text(json.dumps(capture(args.binary, args.model))+"\n")
    audit(json.loads(args.output.read_text()))
