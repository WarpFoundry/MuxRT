"""Pair a shared decoder with its equal-width control on mixed bursts."""
import argparse
import json
import os
from pathlib import Path

from builders.graph.batch import decoder_pair, digest, inspect
from builders.graph.routes import shared_target
from .graph_batch import jobs, outputs, paired, warm
from .graph_routes import verify


def bind(control, candidate, shared, policy, maximum):
    expected = "decoder-shared-batch-v1" if policy.get("batch_size", 1) > 1 else "decoder-shared-lengths-v1"
    unanimous = policy["schema"] == "decoder-unanimous-v1"
    if unanimous and policy.get("batch_size", 1) > 1:
        expected = "decoder-unanimous-v1"
    if policy["schema"] != expected:
        raise ValueError("expected a shared decoder policy")
    pair = decoder_pair([control, candidate], maximum)
    for key in ("plans_sha256", "files_sha256", "session_mib", "logical_sha256"):
        if pair[key] != policy[key]:
            raise ValueError("different decoder pair")
    width, actual = inspect(shared)
    base, alt = [json.loads((f/"package/muxrt_model.json").read_bytes()) for f in (control, candidate)]
    shared_target([base["targets"]["cuda"], alt["targets"]["cuda"]], policy["lengths"], unanimous=unanimous)
    # inspect() validates admission independently of the graph hash.
    for key in ("max_sessions", "step_batch", "open_batch"):
        base["targets"]["cuda"].pop(key, None)
    if (width != policy.get("batch_size", 1) or width != pair["batch_size"]
            or actual["graph_sha256"] != digest(base)
            or width * actual["session_mib"] != policy["total_session_mib"]
            or actual["worker_sha256"] != pair["files_sha256"]["worker"]
            or actual["weights_sha256"] != pair["files_sha256"]["weights.bin"]):
        raise ValueError("shared package differs from policy")
    return actual["graph_sha256"]


def replay(host, control, candidate, shared, policy, mixes):
    if len({tuple(sorted(m)) for m in mixes}) < 2 or any(
            not m or any(type(n) is not int or n <= 0 for n in m) for m in mixes):
        raise ValueError("need at least two distinct prompt mixes")
    sha = bind(control, candidate, shared, policy, max(map(max, mixes)))
    paths = [f/"deploy.json" for f in (control, shared)]
    workloads = []
    for mix in mixes:
        check = verify(host, *paths, policy, mix)
        metadata = dict(prompt_lengths=mix, generated=17, profiles=check["profiles"],
                        verified_sha256=check["output_sha256"])
        if "projection_peaks" in check:
            metadata["projection_peaks"] = check["projection_peaks"]
        if "opening_batches" in check:
            metadata["opening_batches"] = check["opening_batches"]
        workloads.append((jobs(mix, 17), len(mix), 17, metadata))
    env = dict(os.environ, PATH="/nonexistent", MUXRT_POLICY="round-robin")
    for key in ("PYTHONPATH", "MUXRT_MEASURE_WORKER_STEPS", "EDGE_MEASURE_WORKER_STEPS"):
        env.pop(key, None)
    if policy.get("batch_size", 1) > 1:
        # Wait for every reply before issuing the next control request.
        with warm([host, "run", paths[0]], env, lambda rows, size, count: rows[0]) as exchange:
            for wire, size, count, metadata in workloads:
                rows = [exchange(line, 1, count)[0] for line in wire.splitlines(keepends=True)]
                metadata["serial_sha256"] = outputs(rows, size, count)
                if metadata["serial_sha256"] != metadata["verified_sha256"]:
                    raise ValueError("batched output differs from serial control")
    trials = paired([[host, "run", path] for path in paths], env, outputs, workloads)
    if any(t["output_sha256"] != t["verified_sha256"] for t in trials):
        raise ValueError("warm output differs from traced generation")
    return dict(task="decoder-shared-bursts-v1", policy=policy, shared_sha256=sha, trials=trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "control", "candidate", "shared", "policy"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--mix", action="append", nargs="+", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.host, args.control, args.candidate, args.shared,
                            json.loads(args.policy.read_bytes()), args.mix), indent=2))
