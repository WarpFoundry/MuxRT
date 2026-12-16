"""Compare four-slot opening limits on identical mixed-length and boundary bursts."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from check_client_burst import read, verify
from opening_width import trial
from staggered_panel import identity, reduction_receipt, schedule_digest
from subject_sweep import panel

LIMITS = [128, 256, 256, 128]
SIZES = (128, 129, 160, 192, 224, 255, 256, 257)


def workload(cases):
    # Preserve the original order of every four-way burst in the observed gap.
    groups = [cases[i:i+4] for i in range(0, len(cases), 4)
              if 128 < max(len(ids) for ids, _ in cases[i:i+4]) <= 256]
    if not groups:
        raise ValueError("no relevant bursts")
    labels = ["mixed"]*len(groups)
    long = [ids for ids, _ in cases if len(ids) >= max(SIZES)]
    for width in (3, 4):
        for i, size in enumerate(SIZES):
            groups.append([(long[i+j][:size], 8) for j in range(width)])
            labels.append(f"{width}x{size}")
    return labels, groups


def wait_for_release(minimum):
    # Driver memory accounting can lag behind worker exit.
    deadline = monotonic()+30
    while True:
        free, = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
                                         "--format=csv,noheader,nounits"], text=True).splitlines()
        if int(free) >= minimum:
            return
        if monotonic() > deadline:
            raise RuntimeError("insufficient free memory for isolated service")
        sleep(0.25)


def capture(model, binary, groups):
    with TemporaryDirectory() as tmp:
        target = Path(tmp)/"model"
        subprocess.run([binary, "import", model, target, "--max-sessions", "4"],
                       check=True, stdout=subprocess.DEVNULL)
        catalog = json.loads(subprocess.check_output([binary, "resolve", target/"deploy.json"]))
        plan, = catalog["plans"]
        rule = plan["open_batch_expand"]["generate"]
        if (rule != dict(pointer="/input_ids", min_items=2, max_items=256)
                or plan["open_batch_limit"] != {"generate": 2} or plan["step_batch"]["generate"] != 4):
            raise ValueError("unexpected opening rule")
        report = dict(identity(model), schedule=schedule_digest(groups), engine="muxrt",
                      worker=sha256((target/"package/worker").read_bytes()).hexdigest(),
                      layout=plan["options"]["muxrt_resident_layout"], sessions=plan["max_sessions"],
                      context=json.loads((target/"package/muxrt_model.json").read_text())["targets"]["cuda"]["context"],
                      limits=LIMITS, trials=[])
        report.update(reduction_receipt(target, plan))
        path = target/"control.json"
        resident, = [mib for pool, mib in plan["resident_mib"].items() if pool.startswith("cuda:")]
        for limit in LIMITS:
            wait_for_release(resident+512)
            rule["max_items"] = limit
            path.write_text(json.dumps(catalog))
            report["trials"].append(trial(binary, model, path, groups))
            print("completed", limit, flush=True)
        return report


def audit(model, report, labels, groups):
    verify(report, dict(identity(model), schedule=schedule_digest(groups)), "muxrt", "bf16")
    if (report["limits"] != LIMITS or report["layout"] != "projection-cache-36"
            or report.get("bf16_post_norm") != "striped"
            or report.get("bf16_opening_limit") != 256 or report.get("resolved_opening_limit") != 256
            or len(report["trials"]) != len(LIMITS)):
        raise ValueError("unexpected configuration")
    stats = {}
    control = None
    for run in report["trials"]:
        tokens = []
        elapsed = {}
        for label, group, rows in zip(labels, groups, run, strict=True):
            first = []
            for (_, n), row in zip(group, rows, strict=True):
                times = row["ns"]
                if (len(times) != n or len(row["tokens"]) != n or times[0] <= 0
                        or any(type(t) is not int for t in times)
                        or any(type(t) is not int or t < 0 for t in row["tokens"])
                        or any(a >= b for a, b in zip(times, times[1:]))):
                    raise ValueError("bad trace")
                tokens.append(row["tokens"])
                first.append(times[0])
            costs = elapsed.setdefault(label, [0, 0, 0])
            costs[0] += max(first)
            costs[1] += sum(first)/len(first)
            costs[2] += 1
        for label, (last, avg, count) in elapsed.items():
            stats.setdefault(label, []).append((last/count/1e6, avg/count/1e6))
        if control is not None and tokens != control:
            raise ValueError("opening limit changed output tokens")
        control = tokens
    for label, samples in stats.items():
        print(label, *(round(n, 2) for sample in samples for n in sample))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("data", "model", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--binary", type=Path)
    args = parser.parse_args()
    labels, groups = workload(panel(args.data, args.model)[1])
    if args.binary:
        report = capture(args.model, args.binary, groups)
        args.output.write_text(json.dumps(report)+"\n")
    else:
        report = read(args.output.parent, args.output.name.removesuffix(".json"))
    audit(args.model, report, labels, groups)
