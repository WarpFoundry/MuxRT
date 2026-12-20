"""Compare two worker builds with the same routed graph, including mixed launches."""
import argparse
import json
import os
from pathlib import Path

from builders.graph.batch import hardware, inspect, sha
from .graph_batch import diagnostic, jobs, matched_packages, outputs, paired
from .graph_routes import verify


def compare(host, reference, before, after, mixes):
    folders = (before, after)
    widths, identity = matched_packages(folders, inspect, "routed", True)
    manifest = json.loads((before/"package/muxrt_model.json").read_bytes())
    route = manifest["targets"]["cuda"]["worker_options"]["length_route"]
    if widths[0] < 2 or "batch_rule" in route:
        raise ValueError("expected a per-request batched route")
    # Fixed test fixture only. Never reuse a deployment recommendation after
    # replacing its worker. Deployment qualification requires fresh panels.
    policy = dict(schema="decoder-shared-batch-v1", lengths=route["lengths"],
                  batch_size=widths[0], host_sha256=sha(host), hardware=hardware())
    paths = [folder/"deploy.json" for folder in folders]
    commands = [[host, "run", path] for path in paths]
    env = dict(os.environ, PATH="/nonexistent", MUXRT_POLICY="round-robin")
    for key in ("PYTHONPATH", "MUXRT_MEASURE_WORKER_STEPS", "EDGE_MEASURE_WORKER_STEPS"):
        env.pop(key, None)
    checks = [diagnostic(cmd, env)[0] for cmd in commands]
    if checks[0] != checks[1]:
        raise ValueError("different full-vocabulary diagnostics")
    workloads = []
    observed = False
    for mix in mixes:
        if not mix or min(mix) < 1:
            raise ValueError("invalid prompt lengths")
        traces = []
        if set(route["lengths"]).intersection(mix):
            traces = [verify(host, reference/"deploy.json", path, policy, mix) for path in paths]
            if "mixed_projections" in traces[0]:
                raise ValueError("control worker already shares projections")
            observed |= "mixed_projections" in traces[1]
        workloads.append((jobs(mix, 17), len(mix), 17, dict(lengths=mix, checks=traces)))
    if not observed:
        raise ValueError("no mixed projection observed")
    trials = paired(commands, env, outputs, workloads)
    for trial in trials:
        if any(check["output_sha256"] != trial["output_sha256"] for check in trial["checks"]):
            raise ValueError("timed output differs from control")
    return dict(**identity, route=policy, diagnostic_sha256=checks[0], trials=trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "reference", "before", "after"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mix", nargs="+", type=int, action="append", required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.host, args.reference, args.before, args.after, args.mix), indent=2))
