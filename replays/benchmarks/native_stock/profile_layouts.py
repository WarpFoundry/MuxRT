"""Cross-check two workload-specific resolutions on independent four-way bursts."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from client_burst import memory_samples, streamed
from staggered_panel import sequence_groups


def layout_score(sample, base):
    """Independent check for one unweighted batch without deadlines."""
    batch, = sample["batches"]
    ref, = base["batches"]
    if not ref.get("balance_phases"):
        return sample["total_us"]
    phases = ("first_output_us", "remaining_us")
    if not all(ref["phase_medians"][k] for k in phases):
        return sample["total_us"]
    scaled = [base["total_us"] * batch["phase_medians"][k] // ref["phase_medians"][k]
              for k in phases]
    return (sum(scaled) + 1) // 2


def calibrate(binary, deployment, plugin, model, root, length, seed=93624173, balance=False):
    jobs = sequence_groups(model, plugin, seed)[0][0]
    batch = [dict(task="generate", input=dict(input_ids=ids, max_new_tokens=length))
             for ids, _ in jobs]
    work = root / "work.json"
    entry = dict(count=1, jobs=batch)
    if balance:
        entry["balance_phases"] = True
    work.write_text(json.dumps(dict(compare_profiles=True, batches=[entry])))
    report = json.loads(subprocess.check_output([binary, "tune", deployment, work]))
    catalog = json.loads(subprocess.check_output([binary, "resolve", deployment]))
    plan, = catalog["plans"]
    candidates = report["samples"] + [report["smaller_profile"]] + report["smaller_layouts"]
    winner = plan["options"]["muxrt_resolution"]["layout_timing"]
    if any(s["batches"][0].get("balance_phases", False) != balance for s in candidates):
        raise ValueError("unexpected calibration objective")
    scores = [layout_score(s, candidates[0]) for s in candidates]
    if winner not in candidates or scores[candidates.index(winner)] != min(scores):
        raise ValueError("resolved plan does not match the calibration objective")
    if plan["options"].get("muxrt_resident_layout") != winner["layout"]:
        raise ValueError("layout does not match selected timing")
    live = root / f"{length}.json"
    live.write_text(json.dumps(catalog))
    return live, catalog, report


def replay(binary, model, budget, groups, frozen, references, length):
    live, catalog, report = frozen
    plan, = catalog["plans"]
    queue, = plan["compute"]
    domain = catalog["compute_devices"][queue]["pool_domain"]
    if catalog["devices"][domain] != budget:
        raise ValueError("unexpected memory limit")
    record = dict(tuned=length, profile=plan["profile"],
                  layout=plan["options"].get("muxrt_resident_layout"),
                  resident_mib=plan["resident_mib"][domain], report=report, trials=[])
    with subprocess.Popen([binary, "run", live], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          start_new_session=True) as proc:
        try:
            with memory_samples(proc, record, budget):
                key = 0
                for i, group in enumerate([groups[0]] + groups):
                    for count in (1, 64):
                        rows = streamed(proc, model, [(ids, count) for ids, _ in group], key)
                        key += len(group)
                        if not i:
                            continue
                        digest = sha256(json.dumps([r["tokens"] for r in rows]).encode()).hexdigest()
                        if references.setdefault((i, count), digest) != digest:
                            raise ValueError(f"token mismatch in burst {i} at length {count}")
                        record["trials"].append(dict(group=i, tokens=count, output_sha256=digest,
                                                     completion_ns=max(r["ns"][-1] for r in rows)))
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("service failed")
    return record


def prepare(binary, model, budget, target):
    subprocess.run([binary, "import", model, target, "--max-sessions", "4"],
                   check=True, stdout=subprocess.DEVNULL)
    deployment = target / "deploy.json"
    initial = json.loads(subprocess.check_output([binary, "resolve", deployment]))
    plan, = initial["plans"]
    queue, = plan["compute"]
    domain = initial["compute_devices"][queue]["pool_domain"]
    config = json.loads(deployment.read_text())
    config["memory_limits_mib"] = {domain: budget}
    deployment.write_text(json.dumps(config))
    return deployment


def run(binary, model, plugin, budget, root):
    os.environ["MUXRT_CACHE"] = str(root / "cache")
    target = root / "model"
    deployment = prepare(binary, model, budget, target)
    frozen = {n: calibrate(binary, deployment, plugin, model, root, n) for n in (64, 1)}
    groups, _ = sequence_groups(model, plugin, 94724631)
    references = {}
    return dict(model=model.name, worker=sha256((target / "package/worker").read_bytes()).hexdigest(),
                runs=[replay(binary, model, budget, groups, frozen[n], references, n) for n in (1, 64)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("plugin", type=Path)
    parser.add_argument("budget", type=int)
    parser.add_argument("--prepare-bundle", type=Path,
                        help="keep a 64-token tuned deployment for independent client_burst runs")
    parser.add_argument("--balance-phases", action="store_true",
                        help="give equal relative weight to first and remaining output")
    args = parser.parse_args()
    if args.balance_phases and args.prepare_bundle is None:
        parser.error("--balance-phases requires --prepare-bundle")
    with TemporaryDirectory() as tmp:
        if args.prepare_bundle is not None:
            deployment = prepare(args.binary, args.model, args.budget, args.prepare_bundle)
            _, _, report = calibrate(args.binary, deployment, args.plugin, args.model,
                                     Path(tmp), 64, seed=94724631, balance=args.balance_phases)
            print(json.dumps(report))
        else:
            print(json.dumps(run(args.binary, args.model, args.plugin, args.budget, Path(tmp))))
