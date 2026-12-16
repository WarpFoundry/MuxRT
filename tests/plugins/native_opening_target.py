"""Replay the calibrated opening range and its declared control on the same layout."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

LENGTHS = (8, 32, 64, 96, 128)


def jobs(length, offset):
    return [dict(task="generate", input=dict(input_ids=[1, 2, 3, 4]*(length//4-1)+[1, 2, 3, offset+i],
                                              max_new_tokens=4)) for i in range(4)]


def replay(binary, path, model, cap, target, reference):
    records = []
    with subprocess.Popen([binary, "run", path], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as proc:
        seq = 0
        for turn in range(6):
            for length in LENGTHS:
                batch = [dict(j, id=str(seq+i), model=model, trace=True)
                         for i, j in enumerate(jobs(length, 31))]
                seq += len(batch)
                print(json.dumps(batch), file=proc.stdin, flush=True)
                rows = sorted((json.loads(proc.stdout.readline()) for _ in batch), key=lambda r: int(r["id"]))
                outputs = []
                waits = []
                for job, row in zip(batch, rows, strict=True):
                    if row["id"] != job["id"] or len(row["ok"]["token_ids"]) != 4:
                        raise ValueError("unexpected output")
                    outputs.append(row["ok"]["token_ids"])
                    if row["trace"][0]["batch_width"] != (4 if length <= cap else 2):
                        raise ValueError("unexpected opening width")
                    first = next(t["finish_us"] for t in row["trace"] if t["tokens"])
                    waits.append(first-row["request_accepted_us"])
                if reference.setdefault(length, outputs) != outputs:
                    raise ValueError("generated IDs changed")
                if turn:
                    finish = max(r["trace"][-1]["finish_us"] for r in rows)
                    elapsed = finish-min(r["request_accepted_us"] for r in rows)
                    records.append(dict(length=length, waits=waits, elapsed=elapsed,
                                        overrun=sum(max(0, w-target) for w in waits)))
        proc.stdin.close()
        if proc.wait(timeout=60):
            raise RuntimeError("service failed")
    return records


def cost(row, limited):
    timing = row["opening_trial"]["limited" if limited else "expanded"]
    total = timing["first_output_us"]+timing["remaining_us"]
    return timing["first_output_overrun_us"]*row["count"], total*row["count"]


def best(sample, pct=None):
    def rank(cap):
        costs = [cost(row, n > cap) for row, n in zip(sample["batches"], LENGTHS, strict=True)]
        return (*map(sum, zip(*costs)), -cap)
    def allowed(cap):
        return pct is None or all(
            100*cost(row, n > cap)[1] <= (100+pct)*cost(row, False)[1]
            for row, n in zip(sample["batches"], LENGTHS, strict=True))
    return min(rank(cap) for cap in (0, *LENGTHS) if allowed(cap))


def run(binary, model, target, root, base_only=False, pct=None):
    os.environ["MUXRT_CACHE"] = str(root/"cache")
    pkg = root/"model"
    subprocess.run([binary, "import", model, pkg, "--max-sessions", "4"],
                   stdout=subprocess.DEVNULL, check=True)
    if base_only:
        # Strip optional offers from this test package only.
        manifest = pkg/"package/muxrt_model.json"
        data = json.loads(manifest.read_text())
        targets = data["targets"]["cuda"]
        for profile in targets if isinstance(targets, list) else [targets]:
            profile["worker_options"].pop("muxrt_resident_layouts", None)
        manifest.write_text(json.dumps(data))
    deploy = pkg/"deploy.json"
    plan, = json.loads(subprocess.check_output([binary, "resolve", deploy]))["plans"]
    original = plan["open_batch_expand"]
    resident = plan["resident_mib"]
    if original["generate"] != dict(pointer="/input_ids", min_items=2, max_items=128):
        raise ValueError("unexpected package rule")
    workload = root/"workload.json"
    limits = {} if pct is None else dict(max_opening_slowdown_pct=pct)
    workload.write_text(json.dumps(dict(batches=[
        dict(count=1, first_output_target_us=target, jobs=jobs(n, 7), **limits) for n in LENGTHS])))
    report = json.loads(subprocess.check_output([binary, "tune", deploy, workload]))
    catalog = json.loads(subprocess.check_output([binary, "resolve", deploy]))
    plan, = catalog["plans"]
    sample = plan["options"]["muxrt_resolution"]["layout_timing"]
    if base_only and (len(report["samples"]) != 1 or sample["layout"] is not None
                      or resident != plan["resident_mib"] or "muxrt_resident_layout" in plan["options"]):
        raise ValueError("opening calibration changed the base layout or memory grant")
    for item in report["samples"]:
        if any(row["opening_trial"].get("max_opening_slowdown_pct") != pct for row in item["batches"]):
            raise ValueError("opening budget missing or changed")
        if item["total_us"] != best(item, pct)[1]:
            raise ValueError("unexpected completion cost")
    expected = min(report["samples"], key=lambda s: best(s, pct)[:2])
    cap = plan.get("open_batch_expand", {}).get("generate", {}).get("max_items", 0)
    if sample != expected or cap != -best(expected, pct)[2] or sample["layout"] != plan["options"].get("muxrt_resident_layout"):
        raise ValueError("resolution disagrees with independent enumeration")
    path = root/"resolved.json"
    trials = []
    reference = {}
    for tuned in (False, True, True, False):
        live = deepcopy(catalog)
        if not tuned:
            live["plans"][0]["open_batch_expand"] = original
        path.write_text(json.dumps(live))
        rows = replay(binary, path, model.name, cap if tuned else 128, target, reference)
        trials.append(dict(tuned=tuned, rows=rows))
    return dict(model=model.name, target=target, cap=cap, layout=sample["layout"], report=report,
                outputs=sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest(), trials=trials)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("target", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--max-opening-slowdown-pct", type=int)
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        data = run(args.binary, args.model, args.target, Path(folder), args.base_only,
                   args.max_opening_slowdown_pct)
    args.output.write_text(json.dumps(data)+"\n")
    print(data["model"], data["layout"], data["cap"])
    for trial in data["trials"]:
        print(trial["tuned"], *(sum(median(r[field] for r in trial["rows"] if r["length"] == n)
                                    for n in LENGTHS) for field in ("overrun", "elapsed")))
