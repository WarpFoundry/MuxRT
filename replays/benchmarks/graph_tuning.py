"""Compare unmodified and cache-bound projections through warm SDK processes."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
import random
from pathlib import Path
import subprocess

from .graph_gates import paired_timings, session


def check_gate_logits(host, folder, cache):
    # Full logits change the terminal projection shape. Keep this check
    # separate from the production-shape trace and the paired SDK timers.
    rng = random.Random(712)
    checks = []
    for length in (1, 15, 17):
        prompt = [rng.randrange(64) for _ in range(length)]
        job = dict(model="graph", task="forward", id="gate", trace=True,
                   input=dict(token_ids=prompt, max_new_tokens=5, trace_logits=True))
        reference = None
        for mode, expected in (("off", "gated_projection"), ("reuse", "split_gate")):
            env = dict(os.environ, MUXRT_CACHE=str(cache), MUXRT_GRAPH_TUNING=mode,
                       MUXRT_MEASURE_WORKER_STEPS="1")
            row = json.loads(subprocess.check_output([host, "run", folder/"deploy.json"],
                             env=env, text=True, input=json.dumps(job)+"\n", timeout=120))
            ops = [op for step in row["trace"] for op in step["resources"]["operators"]]
            sites = [op for op in ops if op.get("rows") == 1 and
                     op.get("projection_kernel") in ("gated_projection", "split_gate")]
            if not any(op["projection_kernel"] == expected for op in sites):
                raise ValueError("missing gate candidate")
            samples = [op for op in ops if "logits" in op]
            if [op["position"] for op in samples] != list(range(length+4)):
                raise ValueError("incomplete logit trace")
            values = (row["ok"]["token_ids"], [op["logits"] for op in samples])
            if reference is not None and values != reference:
                raise ValueError("gate selection changed logits or IDs")
            reference = values
        checks.append(dict(prompt=prompt, generated=values[0], positions=len(samples),
                           vocabulary=len(values[1][0]), max_absolute_error=0))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "folder", "cache"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--gates-only", action="store_true")
    args = parser.parse_args()
    if args.gates_only:
        os.environ["MUXRT_GRAPH_TUNING_SCOPE"] = "gates"
    else:
        os.environ.pop("MUXRT_GRAPH_TUNING_SCOPE", None)
    graph = json.loads((args.folder/"package/muxrt_model.json").read_text())["targets"]["cuda"]["worker_options"]["graph"]
    length = graph["prefix"]["prefill_rows"]
    prompt = list(range(length))
    if length+16 > graph["nodes"][0]["shape"][0]:
        parser.error("insufficient capacity for a complete prompt block and 16 decode steps")
    job = dict(model="graph", task="forward", id="bindings", trace=True,
               input=dict(token_ids=prompt, max_new_tokens=17))
    env = dict(os.environ, MUXRT_CACHE=str(args.cache), MUXRT_GRAPH_TUNING="reuse",
               MUXRT_MEASURE_WORKER_STEPS="bindings")
    row = json.loads(subprocess.check_output([args.host, "run", args.folder/"deploy.json"],
                     env=env, text=True, input=json.dumps(job)+"\n", timeout=120))
    choices = [op for step in row["trace"] for op in step["resources"]["operators"] if "selection" in op]
    if not choices or not all(op["selection"] == "restored" for op in choices) or not any(
            op["candidate"] for op in choices):
        raise ValueError("expected a fully restored cache with a changed binding")
    if args.gates_only and any(op["projection_kernel"] != "split_gate" and
                               op["projection_kernel"] != "gated_projection" for op in choices):
        raise ValueError("worker did not isolate gate tuning")
    checks = check_gate_logits(args.host, args.folder, args.cache) if args.gates_only else []
    with ExitStack() as stack:
        sessions = {name: session(stack, args.host, args.folder, cache)
                    for name, cache in [("default", None), ("reuse", args.cache)]}
        generated, medians, samples = paired_timings(sessions, prompt)
    assert generated == row["ok"]["token_ids"]
    mapping = json.loads((args.folder/"mapping.json").read_bytes())
    print(json.dumps(dict(graph_sha256=mapping["graph_sha256"], weights_sha256=mapping["weights_sha256"],
        worker_sha256=hashlib.sha256((args.folder/"package/worker").read_bytes()).hexdigest(),
        tuning_scope="gates" if args.gates_only else "all", logit_checks=checks,
        prompt_tokens=length, generated=generated, medians_ms=medians, samples=samples), indent=2))


if __name__ == "__main__":
    main()
