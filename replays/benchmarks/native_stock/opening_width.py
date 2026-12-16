"""Control only the opening width on one installed four-session worker."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess
from tempfile import TemporaryDirectory

from client_burst import streamed
from staggered_panel import four_panel, identity, schedule_digest


def trial(binary, model, path, panel):
    with subprocess.Popen([binary, "run", path], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        streamed(proc, model, panel[0], 0)
        rows = [streamed(proc, model, group, 4*i) for i, group in enumerate(panel, 1)]
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("service failed")
    return rows


def audit(result):
    if result["widths"] != [4, 2, 2, 4] or len(result["trials"]) != 4:
        raise ValueError("missing service order")
    baseline = None
    for width, groups in zip(result["widths"], result["trials"], strict=True):
        tokens = [row["tokens"] for group in groups for row in group]
        if (len(groups) != 8 or any(len(group) != 4 for group in groups)
                or any(len(seq) != 16 for seq in tokens)):
            raise ValueError("incomplete comparison")
        if baseline is not None and tokens != baseline:
            raise ValueError("opening width changed generated IDs")
        baseline = tokens
        first, end = [], []
        for group in groups:
            for row in group:
                times = row["ns"]
                if len(times) != 16 or times[0] <= 0 or any(a >= b for a, b in zip(times, times[1:])):
                    raise ValueError("invalid stream clocks")
                first.append(times[0]/1e6)
            end.append(max(row["ns"][-1] for row in group)/1e6)
        print(width, "mean TTFT ms", round(mean(first), 3), "batch ms", round(mean(end), 3))


def run(binary, model, seed):
    # Rotate arrival positions so both short and long tasks can lead a burst.
    panel = [[(ids, 16) for ids, _ in case[i%4:]+case[:i%4]]
             for i, case in enumerate(four_panel(model, seed)[:8])]
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "model"
        subprocess.run([binary, "import", model, target, "--max-sessions", "4"],
                       check=True, stdout=subprocess.DEVNULL)
        catalog = json.loads(subprocess.check_output([binary, "resolve", target / "deploy.json"]))
        plan, = catalog["plans"]
        # Compare fixed limits even when the package offers an adaptive width.
        plan.pop("open_batch_expand", None)
        limits = plan["open_batch_limit"]
        if limits != {"generate": 2} or plan["step_batch"]["generate"] != 4:
            raise ValueError("expected independent opening and resume widths")
        result = dict(identity(model), seed=seed, schedule=schedule_digest(panel),
                      worker=sha256((target / "package/worker").read_bytes()).hexdigest(),
                      widths=[4, 2, 2, 4], trials=[])
        path = target / "control.json"
        for width in result["widths"]:
            if width == 4:
                plan.pop("open_batch_limit", None)
            else:
                plan["open_batch_limit"] = limits
            path.write_text(json.dumps(catalog))
            result["trials"].append(trial(binary, model, path, panel))
        return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=410717)
    args = parser.parse_args()
    result = run(args.binary, args.model, args.seed)
    args.output.write_text(json.dumps(result) + "\n")
    audit(result)
