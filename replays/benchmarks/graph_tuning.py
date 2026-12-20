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


def check_gate_logits(host, folder, cache, full_prompt=None, *, split=True, required=()):
    # Full logits change the terminal projection shape. Keep this check
    # separate from the production-shape trace and the paired SDK timers.
    rng = random.Random(712)
    checks = []
    prompts = [[rng.randrange(64) for _ in range(n)] for n in (1, 15, 17)]
    if not split:
        prompts = []
    if full_prompt is not None:
        prompts.append(full_prompt)
    for prompt in prompts:
        length = len(prompt)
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
            if split and not any(op["projection_kernel"] == expected for op in sites):
                raise ValueError("missing gate candidate")
            samples = [op for op in ops if "logits" in op]
            if [op["position"] for op in samples] != list(range(length+4)):
                raise ValueError("incomplete logit trace")
            if prompt is full_prompt and mode == "reuse":
                if required:
                    if not required.issubset(changed_prefill(ops)):
                        raise ValueError("missing calibrated prefill binding in full trace")
                elif not any(op.get("rows") == length and op.get("candidate") for op in ops):
                    raise ValueError("no calibrated prefill candidate in full trace")
            values = (row["ok"]["token_ids"], [op["logits"] for op in samples])
            if len(values[0]) != 5 or not values[1][0] or any(len(v) != len(values[1][0]) for v in values[1]):
                raise ValueError("incomplete generation or vocabulary")
            if reference is not None and values != reference:
                raise ValueError("gate selection changed logits or IDs")
            reference = values
        checks.append(dict(prompt=prompt, generated=values[0], positions=len(samples),
                           vocabulary=len(values[1][0]), max_absolute_error=0))
    return checks


def binding_symbol(op):
    # Distinguish load depths and row groups within a single kernel family.
    if op.get("packed") is not True:
        raise ValueError("expected a packed projection binding")
    name = op["projection_kernel"]
    rows = "muxrt::cuda::projection::ContiguousRows"
    if name in ("narrow_projection", "narrow_prompt", "paired_prompt", "narrow_block"):
        count = op["groups" if name == "narrow_block" else "tiles"]
        return f"{name}<{count}>"
    if name == "block_projection":
        suffix = f",{op['groups']}" if "groups" in op else ""
        return f"{name}<true{suffix}>"
    if name == "tiled_projection":
        return f"{name}<{op['tiles']},true,{rows}>"
    if name == "gated_projection":
        return f"{name}<{op['groups']},{op['tiles']},{rows}>"
    if name == "split_gate":
        return f"{name}<{op['tiles']}>"
    raise ValueError("unknown projection binding")


def verify_choices(choices, report, host, folder, length):
    mapping = json.loads((folder/"mapping.json").read_bytes())
    if (report["qualification"]["accepted"] is not True or report["prompt_tokens"] != length
            or report["worker_sha256"] != hashlib.sha256((folder/"package/worker").read_bytes()).hexdigest()
            or report["host_sha256"] != hashlib.sha256(host.read_bytes()).hexdigest()
            or any(report[key] != mapping[key] for key in ("graph_sha256", "weights_sha256"))):
        raise ValueError("qualification does not match replay")
    expected = {(r["rows"], r["inputs"], r["outputs"], r["kernel"],
                 r["status"], r.get("candidate"), tuple(r.get("medians_ms", [])))
                for r in report["projection_choices"]}
    actual = {(r["rows"], r["input_columns"], r["columns"], binding_symbol(r),
               r["selection"], r.get("candidate"), tuple(r.get("medians_ms", [])))
              for r in choices}
    if expected != actual:
        raise ValueError("projection choices differ from qualification")


def changed_prefill(ops):
    return {(op["rows"], op["input_columns"], op["columns"], binding_symbol(op))
            for op in ops if op.get("rows", 0) > 1 and op.get("candidate")}


def replay_length(graph, report):
    length = report["prompt_tokens"] if report is not None else graph["prefix"]["prefill_rows"]
    if type(length) is not int or not 1 <= length <= graph["nodes"][0]["shape"][0]-16:
        raise ValueError("expected a valid prompt length with capacity for 16 decode steps")
    return length


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "folder", "cache"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--gates-only", action="store_true")
    parser.add_argument("--qualification", type=Path, help="verify a screened cache including deliberate misses")
    parser.add_argument("--check-prompt-logits", action="store_true",
                        help="compare all logits for the timed prompt in separate diagnostic runs")
    args = parser.parse_args()
    if args.gates_only:
        os.environ["MUXRT_GRAPH_TUNING_SCOPE"] = "gates"
    else:
        os.environ.pop("MUXRT_GRAPH_TUNING_SCOPE", None)
    graph = json.loads((args.folder/"package/muxrt_model.json").read_text())["targets"]["cuda"]["worker_options"]["graph"]
    report = json.loads(args.qualification.read_bytes()) if args.qualification else None
    length = replay_length(graph, report)
    prompt = list(range(length))
    job = dict(model="graph", task="forward", id="bindings", trace=True,
               input=dict(token_ids=prompt, max_new_tokens=17))
    env = dict(os.environ, MUXRT_CACHE=str(args.cache), MUXRT_GRAPH_TUNING="reuse",
               MUXRT_MEASURE_WORKER_STEPS="bindings")
    row = json.loads(subprocess.check_output([args.host, "run", args.folder/"deploy.json"],
                     env=env, text=True, input=json.dumps(job)+"\n", timeout=120))
    choices = [op for step in row["trace"] for op in step["resources"]["operators"] if "selection" in op]
    if not any(op.get("candidate") for op in choices):
        raise ValueError("expected a changed binding")
    if report is not None:
        verify_choices(choices, report, args.host, args.folder, length)
    elif not all(op["selection"] == "restored" for op in choices):
        raise ValueError("expected a fully restored cache")
    if args.gates_only and any(op["projection_kernel"] != "split_gate" and
                               op["projection_kernel"] != "gated_projection" for op in choices):
        raise ValueError("worker did not isolate gate tuning")
    split = any(op["projection_kernel"] == "split_gate" for op in choices)
    required = changed_prefill(choices) if args.check_prompt_logits else set()
    if args.check_prompt_logits and not required:
        parser.error("prompt logit check needs a changed prefill binding")
    full_prompt = prompt if args.check_prompt_logits else None
    checks = check_gate_logits(args.host, args.folder, args.cache, full_prompt, split=split, required=required)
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
