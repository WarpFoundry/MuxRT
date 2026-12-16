"""Compare two resolved BF16 placements on simultaneous long and short requests."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter_ns

from client_burst import memory_samples, stream_jobs
from staggered_panel import sequence_groups


def describe(catalog, models, budget):
    plans = catalog["plans"]
    if [p["model"] for p in plans] != [m.name for m in models]:
        raise ValueError("unexpected model order")
    if set(catalog["prewarm"]) != {p["id"] for p in plans}:
        raise ValueError("both models must be prewarmed")
    domain, = {catalog["compute_devices"][q]["pool_domain"] for p in plans for q in p["compute"]}
    if catalog["devices"][domain] != budget:
        raise ValueError("unexpected pool capacity")
    result = []
    for plan in plans:
        options = plan["options"]
        timing = options["muxrt_resolution"]["layout_timing"]
        if (timing["layout"] != options.get("muxrt_resident_layout")
                or plan["max_sessions"] != 4 or timing["batch_width"] != 4):
            raise ValueError("invalid selected calibration")
        result.append(dict(model=plan["model"], profile=plan["profile"], timing=timing,
                           resident_mib=plan["resident_mib"][domain],
                           files={k: v["sha256"] for k, v in plan["release"].items()}))
    return result


def replay(binary, path, panel, budget, priority, during_decode):
    run = dict(short_priority=priority, start=perf_counter_ns(), trials=[])
    with subprocess.Popen([binary, "run", path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          start_new_session=True) as proc:
        try:
            with memory_samples(proc, run, budget):
                for i, jobs in enumerate([panel[0]] + panel):
                    priorities = [0]*4 + [priority]*4 if priority else None
                    clock = {}
                    stagger = (4, 8 + 6*i) if during_decode else None
                    rows = stream_jobs(proc, jobs, i * len(jobs), priorities=priorities,
                                       clock=clock, stagger=stagger)
                    if i and stagger:
                        run.setdefault("submit_ns", []).append(clock["submit_ns"])
                    if i:
                        run["trials"].append(rows)
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("service failed")
    run["end"] = perf_counter_ns()
    return run


def main(args):
    catalogs = [json.loads(p.read_text()) for p in args.catalogs]
    plans = [describe(c, args.models, args.budget) for c in catalogs]
    if [p["files"] for p in plans[0]] != [p["files"] for p in plans[1]]:
        raise ValueError("release mismatch")
    if args.prioritize_short and catalogs[0] != catalogs[1]:
        raise ValueError("priority replay requires identical catalogs")
    if args.compare_slack:
        hints = [p.pop("opening_slack_us", {}) for p in catalogs[1]["plans"]]
        if args.prioritize_short or catalogs[0] != catalogs[1] or not any(hints):
            raise ValueError("expected only opening slack to differ")
        for plan, hint in zip(plans[1], hints, strict=True):
            plan["opening_slack_us"] = hint
    groups = [sequence_groups(m, p, args.seed)[0]
              for m, p in zip(args.models, args.profiles, strict=True)]
    panel = [[(m.name, ids, n) for m, group, n in zip(args.models, pair, (64, 1), strict=True)
              for ids, _ in group] for pair in zip(*groups, strict=True)]
    data = dict(seed=args.seed, budget=args.budget, plans=plans,
                binary=sha256(args.binary.read_bytes()).hexdigest(),
                prompts=sha256(json.dumps(panel).encode()).hexdigest(), runs=[])
    for index in (0, 1, 1, 0):
        run = replay(args.binary, args.catalogs[index], panel, args.budget,
                     2 if args.prioritize_short and index else 0, args.during_decode)
        data["runs"].append(dict(placement=index, **run))
        print(index, run["gpu_memory"], flush=True)
    args.output.write_text(json.dumps(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    for name in ("catalogs", "models", "profiles"):
        parser.add_argument("--" + name, nargs=2, type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--prioritize-short", action="store_true")
    parser.add_argument("--compare-slack", action="store_true")
    parser.add_argument("--during-decode", action="store_true")
    main(parser.parse_args())
