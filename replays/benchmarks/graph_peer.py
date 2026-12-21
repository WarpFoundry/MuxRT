"""Compare two worker builds or two attention rules on the same routed graph."""
import argparse
import json
import os
from pathlib import Path

from builders.graph.batch import inspect, sha
from builders.graph.device import hardware
from .graph_batch import diagnostic, matched_packages, outputs, paired
from .graph_routes import route_jobs, verify


def compare(host, reference, before, after, mixes, *, attention=False, executor=False):
    folders = (before, after)
    manifest = json.loads((before/"package/muxrt_model.json").read_bytes())
    if attention:
        # One binary, one graph. The only permitted change is the opt-in rule.
        widths, info = zip(*(inspect(folder) for folder in folders))
        other = json.loads((after/"package/muxrt_model.json").read_bytes())
        rule = other["targets"]["cuda"]["worker_options"]["length_route"].pop("batch_rule", None)
        if (rule != "shared_attention" or other != manifest or widths[0] != widths[1]
                or any(info[0][k] != info[1][k] for k in ("worker_sha256", "weights_sha256", "session_mib"))):
            raise ValueError("expected identical packages except the shared attention rule")
        identity = dict(task="routed-attention-comparison", packages=info)
    else:
        widths, identity = matched_packages(folders, inspect, "routed", True)
    route = manifest["targets"]["cuda"]["worker_options"]["length_route"]
    if widths[0] < 2 or "batch_rule" in route:
        raise ValueError("expected a per-request batched route")
    # Fixed test fixture only. Never reuse a deployment recommendation after
    # replacing its worker. Deployment qualification requires fresh panels.
    policy = dict(schema="decoder-shared-batch-v1", lengths=route["lengths"],
                  batch_size=widths[0], host_sha256=sha(host), hardware=hardware(host))
    paths = [folder/"deploy.json" for folder in folders]
    commands = [[host, "run", path] for path in paths]
    env = dict(os.environ, PATH="/nonexistent", MUXRT_POLICY="round-robin")
    for key in ("PYTHONPATH", "MUXRT_MEASURE_WORKER_STEPS", "EDGE_MEASURE_WORKER_STEPS"):
        env.pop(key, None)
    checks = [diagnostic(cmd, env)[0] for cmd in commands]
    if checks[0] != checks[1]:
        raise ValueError("different full-vocabulary diagnostics")
    workloads = []
    fields = {"mixed_attention_tiles", "mixed_attention_tails"} if attention else {"mixed_projections"}
    observed = False
    for mix in mixes:
        if not mix or min(mix) < 1:
            raise ValueError("invalid prompt lengths")
        traces = []
        if executor or set(route["lengths"]).intersection(mix):
            candidate = dict(policy, schema="decoder-attention-v1") if attention else policy
            traces = [verify(host, reference/"deploy.json", path, rule, mix)
                      for path, rule in zip(paths, (policy, candidate), strict=True)]
            if executor:
                if not all(t.get("mixed_projections") for t in traces):
                    raise ValueError("both executors must share projections")
            elif fields.intersection(traces[0]):
                raise ValueError("control worker already shares the tested operation")
            observed |= bool(fields.intersection(traces[1]))
        workloads.append((route_jobs(reference/'deploy.json', mix), len(mix), 17, dict(lengths=mix, checks=traces)))
    if not observed:
        raise ValueError("no mixed launch observed")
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--executor", action="store_true", help="require mixed projections on both workers")
    mode.add_argument("--attention", action="store_true", help="compare against a projection-sharing worker")
    args = parser.parse_args()
    print(json.dumps(compare(args.host, args.reference, args.before, args.after, args.mix,
                             attention=args.attention, executor=args.executor), indent=2))
