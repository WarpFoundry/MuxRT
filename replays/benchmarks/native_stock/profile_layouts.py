"""Cross-check two workload-specific resolutions on independent four-way bursts."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from client_burst import memory_samples, streamed
from staggered_panel import sequence_groups, schedule_digest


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


def verify_selection(report, winner, layout, balance=False, slack=None, single_profile=False,
                     *, prefer_memory=False, profile=None, resident_mib=None):
    """Check the four-request single-batch replay against all reported candidates."""
    candidates = report["samples"]
    if single_profile:
        if "smaller_profile" in report or "smaller_layouts" in report:
            raise ValueError("unexpected alternate profile")
    else:
        if "smaller_profile" not in report:
            raise ValueError("missing alternate profile")
        candidates = candidates + [report["smaller_profile"]] + report.get("smaller_layouts", [])
    if not report["samples"] or len(candidates) < 2:
        raise ValueError("missing layout comparison")
    for sample in candidates:
        batch, = sample["batches"]
        if (batch.get("balance_phases", False) != balance or batch.get("require_phase_gains")
                or batch["count"] != 1 or batch["batch_width"] != 4 or sample["batch_width"] != 4
                or any(batch.get(key) is not None for key in
                       ("completion_target_us", "first_output_target_us", "continuation_target_us"))
                or batch.get("opening_trial")):
            raise ValueError("unexpected calibration objective")
        first, tail = batch["first_output_us"], batch["remaining_us"]
        if (first < 0 or tail < 0 or first + tail <= 0 or first != sample["first_output_us"]
                or tail != sample["remaining_us"] or first + tail != sample["total_us"]):
            raise ValueError("inconsistent calibration durations")
    scores = [layout_score(s, candidates[0]) for s in candidates]
    if slack is not None and (balance or type(slack) is not int or not 0 <= slack < 2**32):
        raise ValueError("invalid completion tolerance")
    if type(report.get("completion_slack_pct")) is not type(slack) or report.get("completion_slack_pct") != slack:
        raise ValueError("unexpected completion tolerance")
    if report.get("prefer_memory", False) is not prefer_memory or (prefer_memory and slack is None):
        raise ValueError("unexpected memory preference")
    if slack is not None:
        ceiling = min(scores) * (100 + slack) // 100
        if prefer_memory:
            charges = report.get("charges", [])
            if (len(charges) != len(candidates) or type(resident_mib) is not int
                    or any(type(c["resident_mib"]) is not int or c["resident_mib"] < 0
                           or c["layout"] != s["layout"] for c, s in zip(charges, candidates))):
                raise ValueError("missing or inconsistent calibration charges")
            smallest = min(c["resident_mib"] for c, score in zip(charges, scores) if score <= ceiling)
            if not any(s == winner and score <= ceiling and c["resident_mib"] == smallest == resident_mib
                       and c["profile"] == profile and c["layout"] == layout
                       for c, score, s in zip(charges, scores, candidates)):
                raise ValueError("wrong minimum-resident layout or timing")
            return
        scores = [s["first_output_us"] if s["total_us"] <= ceiling else float("inf")
                  for s in candidates]
    if winner not in candidates or scores[candidates.index(winner)] != min(scores):
        raise ValueError("resolved plan does not match the calibration objective")
    if layout != winner["layout"]:
        raise ValueError("layout does not match selected timing")


PREPARE_SEED = 94724631


def replay_context(binary, target, plugin, model, budget):
    jobs = sequence_groups(model, plugin, PREPARE_SEED)[0][0]
    return dict(seed=PREPARE_SEED, schedule=schedule_digest([jobs]), budget_mib=budget,
                host_sha256=sha256(binary.read_bytes()).hexdigest(),
                worker_sha256=sha256((target/"package/worker").read_bytes()).hexdigest(),
                profile_sha256=sha256(plugin.read_bytes()).hexdigest())


def calibrate(binary, deployment, plugin, model, root, length, seed=93624173, balance=False, slack=None, single_profile=False, prefer_memory=False):
    jobs = sequence_groups(model, plugin, seed)[0][0]
    batch = [dict(task="generate", input=dict(input_ids=ids, max_new_tokens=length))
             for ids, _ in jobs]
    work = root / "work.json"
    entry = dict(count=1, jobs=batch)
    if balance:
        entry["balance_phases"] = True
    workload = dict(batches=[entry])
    if not single_profile:
        workload["compare_profiles"] = True
    if slack is not None:
        workload["completion_slack_pct"] = slack
    if prefer_memory:
        workload["prefer_memory"] = True
    work.write_text(json.dumps(workload))
    report = json.loads(subprocess.check_output([binary, "tune", deployment, work]))
    catalog = json.loads(subprocess.check_output([binary, "resolve", deployment]))
    plan, = catalog["plans"]
    options = plan["options"]
    queue, = plan["compute"]
    domain = catalog["compute_devices"][queue]["pool_domain"]
    verify_selection(report, options["muxrt_resolution"]["layout_timing"],
                     options.get("muxrt_resident_layout"), balance, slack, single_profile,
                     prefer_memory=prefer_memory, profile=plan.get("profile"),
                     resident_mib=plan["resident_mib"][domain])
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
    parser.add_argument("--single-profile", action="store_true",
                        help="compare only layouts of the resolved profile for a tight memory budget")
    parser.add_argument("--prefer-memory", action="store_true",
                        help="minimize resident MiB within the completion tolerance")
    objectives = parser.add_mutually_exclusive_group()
    objectives.add_argument("--completion-slack-pct", type=int,
                            help="prefer earliest first output within this percent of fastest completion")
    objectives.add_argument("--balance-phases", action="store_true",
                            help="give equal relative weight to first and remaining output")
    args = parser.parse_args()
    if args.prefer_memory and args.completion_slack_pct is None:
        parser.error("--prefer-memory requires --completion-slack-pct")
    if args.completion_slack_pct is not None and not 0 <= args.completion_slack_pct < 2**32:
        parser.error("--completion-slack-pct requires a nonnegative 32-bit integer")
    if (args.single_profile or args.balance_phases or args.completion_slack_pct is not None) and args.prepare_bundle is None:
        parser.error("objective options require --prepare-bundle")
    with TemporaryDirectory() as tmp:
        if args.prepare_bundle is not None:
            deployment = prepare(args.binary, args.model, args.budget, args.prepare_bundle)
            _, _, report = calibrate(args.binary, deployment, args.plugin, args.model,
                                     Path(tmp), 64, seed=PREPARE_SEED, balance=args.balance_phases,
                                     slack=args.completion_slack_pct, single_profile=args.single_profile,
                                     prefer_memory=args.prefer_memory)
            report["replay"] = replay_context(args.binary, args.prepare_bundle, args.plugin, args.model, args.budget)
            print(json.dumps(report))
        else:
            print(json.dumps(run(args.binary, args.model, args.plugin, args.budget, Path(tmp))))
