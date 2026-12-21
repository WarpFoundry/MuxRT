"""Measure a diagnostic row budget with identical production graph settings."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

from builders.graph.device import CudaDevice
from .graph_baseline import CAPACITY, NEW, bind_stream, check_package, digest, panel, run


def inspect(source, folder, audit, *, capacity=CAPACITY, packed=False):
    identity = check_package(source, folder, json.loads(audit.read_text()), capacity=capacity, profiled=True)
    manifest = json.loads((folder/"package/muxrt_model.json").read_text())
    target = manifest["targets"]["cuda"]
    target.pop("session_mib")
    graph = target["worker_options"]["graph"]
    identity["diagnostic_rows"] = graph["prefix"].pop("diagnostic_rows", None)
    if packed:
        slots = graph["prefix"].pop("scratch_slots", None)
        if not isinstance(slots, list) or not slots:
            raise ValueError("expected an explicit packed scratch plan")
        identity["scratch_slots"] = slots
    identity["workspace_bytes"] = json.loads((folder/"mapping.json").read_text())["workspace_bytes"]
    return dict(identity=identity, runs=[]), manifest


def trace(host, folder, count, *, prompt=None, prefill_rows=None):
    request = dict(id="diagnostic", model="graph", task="forward", trace=True,
                   input=dict(token_ids=prompt if prompt is not None else list(range(3, 3+count)), max_new_tokens=2, trace_logits=True))
    if prefill_rows is not None:
        request["input"]["prefill_rows"] = prefill_rows
    with tempfile.TemporaryDirectory() as cache:
        env = dict(os.environ, MUXRT_CACHE=cache, MUXRT_MEASURE_WORKER_STEPS="1", MUXRT_GRAPH_TUNING="off")
        env.pop("PYTHONPATH", None)
        result = json.loads(subprocess.check_output([host, "run", folder/"deploy.json"],
                            env=env, input=json.dumps(request)+"\n", text=True, timeout=120))
    rows = [op for step in result["trace"] for op in step["resources"]["operators"] if "logits" in op]
    if [row["position"] for row in rows] != list(range(count+1)):
        raise ValueError("missing diagnostic positions")
    scores = [row["logits"] for row in rows]
    if not scores[0] or any(len(row) != len(scores[0]) for row in scores):
        raise ValueError("invalid diagnostic width")
    return dict(steps=[step["phase"] for step in result["trace"]], ids=result["ok"]["token_ids"],
                positions=len(rows), width=len(scores[0]),
                logits_sha256=hashlib.sha256(json.dumps(scores, allow_nan=False).encode()).hexdigest())


def compare(args):
    control, before = inspect(args.source, args.uncapped, args.control_audit, capacity=args.capacity)
    candidate, after = inspect(args.source, args.capped, args.candidate_audit,
                               capacity=args.capacity, packed=args.packed)
    a, b = control["identity"], candidate["identity"]
    if (before != after or a["diagnostic_rows"] is not None or
            type(b["diagnostic_rows"]) is not int or not 1 <= b["diagnostic_rows"] < a["prefill_rows"]
            or any(a[k] != b[k] for k in ("worker_sha256", "weights_sha256"))):
        raise ValueError("expected identical deployments except diagnostic limit and workspace")
    if args.packed and b["workspace_bytes"] >= a["workspace_bytes"]:
        raise ValueError("packing did not reduce the workspace")
    config = SimpleNamespace(host=args.host, capacity=args.capacity)
    bind_stream(config, a, b)
    seed = 2901
    cases = panel(args.source, seed)
    hardware = CudaDevice(args.host).label
    reports = dict(uncapped=control, capped=candidate)
    order = ["uncapped", "capped", "capped", "uncapped"]
    reference = None
    for name in order:
        with tempfile.TemporaryDirectory() as cache:
            config.folder = getattr(args, name)
            result = run(config, "muxrt", cases, cache)
        outputs = [(s["case"], s["length"], s["ids"]) for s in result["samples"]]
        if reference is not None and outputs != reference:
            raise ValueError("diagnostic budget changed production output")
        reference = outputs
        reports[name]["runs"].append(result)
    if args.trace_length:
        if not b["diagnostic_rows"] < args.trace_length <= a["prefill_rows"]:
            raise ValueError("choose a trace crossing the diagnostic limit within one production block")
        for name, report in reports.items():
            report["trace"] = trace(args.host, getattr(args, name), args.trace_length)
        if any(control["trace"][key] != candidate["trace"][key] for key in ("ids", "logits_sha256")):
            raise ValueError("diagnostic outputs differ")
    return dict(hardware=hardware, host_sha256=digest(args.host), capacity=args.capacity,
                seed=seed, generated=NEW, order=order,
                prompts_sha256=hashlib.sha256(json.dumps(cases).encode()).hexdigest(), **reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "source", "uncapped", "control_audit", "capped", "candidate_audit"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--capacity", type=int, default=CAPACITY)
    parser.add_argument("--packed", action="store_true",
                        help="allow and verify a smaller candidate workspace with explicit scratch slots")
    parser.add_argument("--trace-length", type=int, help="compare all logits for a short prompt")
    print(json.dumps(compare(parser.parse_args()), indent=2))
