"""Check native length routing against a fixed plan on a mixed request burst."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from statistics import median

from builders.graph.batch import sha
from builders.graph.device import CudaDevice, hardware
from builders.graph.routes import BATCH_RULES
from .graph_batch import jobs, outputs, warm


def measure(host, deployments, wire, size, expected, env):
    device = CudaDevice(host)
    results = {name: dict(ms=[], resident_mib=[]) for name in deployments}
    for name in [*deployments, *reversed(deployments)]:
        pid = []
        samples = results[name]
        with (device.monitor() as sample,
              warm([host, "run", deployments[name]], env, on_start=pid.append) as exchange):
            for i in range(-2, 6):
                digest, elapsed = exchange(wire, size, 17)
                if digest != expected:
                    raise ValueError("warm output mismatch")
                if i >= 0:
                    memory = sample(pid[0])
                    if not 0 < memory < 2**60:
                        raise ValueError("no valid process group memory sample")
                    samples["ms"].append(elapsed)
                    samples["resident_mib"].append(memory / 2**20)
    for row in results.values():
        row["median_ms"] = median(row["ms"])
        row["median_resident_mib"] = median(row["resident_mib"])
    return results


def opening_batches(rows, width):
    groups = {}
    for row in rows:
        step = row["trace"][0]
        groups.setdefault((step["turn"], step["dispatch_us"]), []).append(int(row["id"]))
    batches = list(groups.values())
    sizes = {i: len(batch) for batch in batches for i in batch}
    if any(not 1 <= sizes[int(row["id"])] <= width or
           sizes[int(row["id"])] != row["trace"][0]["batch_width"] for row in rows):
        raise ValueError("incomplete opening batch")
    return batches


def route_jobs(control, lengths, trace=False):
    manifest = json.loads((control.parent/"package/muxrt_model.json").read_bytes())
    nodes = manifest["targets"]["cuda"]["worker_options"]["graph"]["nodes"]
    return jobs(lengths, 17, trace, vocab=nodes[-1]["shape"][1])


def verify(host, control, routed, policy, lengths, compare_separate=None):
    if sha(host) != policy["host_sha256"] or hardware(host) != policy["hardware"]:
        raise ValueError("route replay host or hardware mismatch")
    env = dict(os.environ, PATH="/nonexistent", MUXRT_POLICY="round-robin")
    env.pop("PYTHONPATH", None)
    catalog = json.loads(subprocess.check_output([host, "resolve", routed], env=env, timeout=60))
    selected = set(policy["lengths"])
    unanimous = policy["schema"] == "decoder-unanimous-v1"
    rule = BATCH_RULES.get(policy["schema"])
    shared = rule is not None or policy["schema"] in ("decoder-shared-lengths-v1", "decoder-shared-batch-v1")
    if shared:
        plan, = catalog["plans"]
        if (plan["options"]["length_route"].get("batch_rule") != rule
                or plan["options"]["length_route"]["lengths"] != policy["lengths"]
                or plan["max_sessions"] != policy.get("batch_size", 1)):
            raise ValueError("unexpected shared plan")
    else:
        profiles = {plan["id"]: plan["profile"] for plan in catalog["plans"]}
        if len(profiles) != 2 or set(profiles.values()) != {"control", "candidate"}:
            raise ValueError("expected two profiles")
    if not selected.issubset(lengths) or not set(lengths)-selected:
        raise ValueError("exercise every selected length and at least one fallback")
    wire = route_jobs(control, lengths)
    expected = None
    for deployment in (control, routed):
        raw = subprocess.check_output([host, "run", deployment], input=wire, env=env, timeout=120)
        rows = list(map(json.loads, raw.splitlines()))
        current = outputs(rows, len(lengths), 17)
        if expected is not None and current != expected:
            raise ValueError("routed output differs from control")
        expected = current
    if shared:
        raw = subprocess.check_output([host, "run", routed], input=route_jobs(control, lengths, True),
                                      env=dict(env, MUXRT_MEASURE_WORKER_STEPS="bindings"), timeout=120)
        traced = list(map(json.loads, raw.splitlines()))
        if outputs(traced, len(lengths), 17) != expected:
            raise ValueError("tracing changed output")
        actual = []
        peaks = {"control": 0, "candidate": 0}
        mixed = {}
        for row in sorted(traced, key=lambda r: int(r["id"])):
            steps = [[op["graph_profile"] for op in step["resources"]["operators"]
                      if "graph_profile" in op] for step in row["trace"]]
            phases = [step["phase"] for step in row["trace"]]
            if (len(steps) < 17 or phases != ["prefill"]*(len(steps)-16) + ["decode"]*16
                    or len(steps[0]) != 1 or steps != [steps[0]] * len(steps)):
                raise ValueError("missing or inconsistent graph selection")
            profile = steps[0][0]
            actual.append(profile)
            for step in row["trace"]:
                for op in step["resources"]["operators"]:
                    if "profile_requests" not in op:
                        peaks[profile] = max(peaks[profile], op.get("projection_requests", 0))
                    for field, kind in (("profile_requests", "projection"),
                                        ("attention_tile_local", "attention_tile"),
                                        ("attention_tail_local", "attention_tail")):
                        if field not in op:
                            continue
                        local, count = op[field], op[kind+"_requests"]
                        if type(local) is not int or type(count) is not int or not 0 < local < count <= policy["batch_size"]:
                            raise ValueError(f"invalid mixed {kind} width")
                        base_width = local if profile == "control" else count-local
                        key = (step["phase"], op["node"], base_width, count-base_width)
                        hits = mixed.setdefault(kind, {}).setdefault(key, {"control": 0, "candidate": 0})
                        hits[profile] += 1
    else:
        actual = [profiles[row["plan"]] for row in sorted(rows, key=lambda r: int(r["id"]))]
    wanted = ["candidate" if n in selected else "control" for n in lengths]
    if unanimous:
        batches = opening_batches(traced, policy["batch_size"])
        for batch in batches:
            if any(lengths[i] not in selected for i in batch):
                for i in batch:
                    wanted[i] = "control"
    if actual != wanted:
        raise ValueError("unexpected native profile")
    result = dict(lengths=lengths, profiles=actual, generated=17, output_sha256=expected,
                  host_sha256=policy["host_sha256"], hardware=policy["hardware"])
    if shared and policy.get("batch_size", 1) > 1:
        result["projection_peaks"] = peaks
        for kind, records in mixed.items():
            launches = {}
            for (phase, _, left, right), hits in records.items():
                n, rem = divmod(hits["control"], left)
                if rem or hits["candidate"] != n*right:
                    raise ValueError(f"inconsistent mixed {kind} trace")
                key = (phase, left, right)
                launches[key] = launches.get(key, 0) + n
            result["mixed_"+kind+"s"] = [
                dict(phase=phase, control=a, candidate=b, launches=n)
                for (phase, a, b), n in sorted(launches.items())]
    if unanimous:
        result["opening_batches"] = batches
    if compare_separate:
        if not shared or policy.get("batch_size", 1) > 1:
            raise ValueError("comparison requires shared routing")
        verify(host, control, compare_separate, dict(policy, schema="decoder-lengths-v1"), lengths)
        result["warm_bursts"] = measure(host, dict(control=control, separate=compare_separate,
                                                   shared=routed), wire, len(lengths), expected, env)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "control", "routed", "policy"):
        parser.add_argument(name, type=Path)
    parser.add_argument("lengths", nargs="+", type=int)
    parser.add_argument("--compare-separate", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.host, args.control, args.routed,
                            json.loads(args.policy.read_bytes()), args.lengths, args.compare_separate), indent=2))
