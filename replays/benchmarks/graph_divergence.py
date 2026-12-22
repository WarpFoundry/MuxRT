"""Replay first disagreements from a verified AxonMill suite outside timed runs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from .graph_baseline import LENGTHS, NEW, check_package, digest, panel
from .graph_choice_replay import score_channel
from .graph_kv_replay import query
from .graph_quality import CAPACITY, LABELS, questions


def summary(scores):
    return dict(top2=scores[:2], lead=scores[0][1] - scores[1][1])


def generation(run, prompt, item, peer):
    step, prefix = item["step"], item["prefix"]
    tokens = item["tokens"]
    if (type(step) is not int or not 0 <= step < NEW or len(prefix) != step
            or item["length"] != len(prompt) or item["consumed"] != len(prompt) + step
            or item["phase"] != ("decode" if step else "prefill")
            or tokens["muxrt"] == tokens[peer]):
        raise ValueError("invalid divergence boundary")
    scores = run(prompt, step + 1)
    if [s[0][0] for s in scores] != prefix + [tokens["muxrt"]]:
        raise ValueError("native trajectory changed before or at divergence")
    fresh, = run(prompt + prefix, 1)
    return dict(case=item["case"], step=step, consumed=item["consumed"], phase=item["phase"],
                peer_token=tokens[peer], native=summary(scores[-1]), fresh=summary(fresh))


def replay(run, cases, prompts, labels, references):
    result = {}
    for peer, report in references.items():
        choices, generations = [], []
        for row in report["choices"]:
            index = row["index"]
            if type(index) is not int or not 0 <= index < len(prompts):
                raise ValueError("invalid question index")
            question = labels["rows"][index]
            gold = labels["letters"][question["answer"]]
            if row["id"] != question["id"] or row["gold"] != gold:
                raise ValueError("question changed")
            tokens = row["tokens"]
            scores, = run(prompts[index], 1)
            if scores[0][0] != tokens["onnx"] or tokens["onnx"] != tokens["pt2"]:
                raise ValueError("native answer changed or frontends disagree")
            choices.append(dict(id=row["id"], gold=gold, peer_token=tokens[peer],
                                consumed=len(prompts[index]), native=summary(scores)))
        for row in report["generations"]:
            index = row["case"]
            if type(index) is not int or not 2 * len(LENGTHS) <= index < len(cases):
                raise ValueError("invalid measured case")
            generations.append(generation(run, cases[index][1], row, peer))
        result[peer] = dict(choices=choices, generations=generations)
    return result


def capture(args):
    suite = json.loads(args.suite.read_bytes())
    workload = suite["workloads"][args.name]
    drift = workload["divergence"]
    setup = suite["setup"]
    audit = json.loads((args.pair/"weight-audit.json").read_bytes())
    identity = check_package(args.source, args.pair/"onnx", audit, capacity=CAPACITY, profiled=True)
    cases = panel(args.source, drift["seed"])
    if (setup["capacity"] != CAPACITY or setup["host_sha256"] != digest(args.host)
            or setup["worker_sha256"] != identity["worker_sha256"]
            or any(workload[k] != identity[k] for k in ("graph_sha256", "checkpoint_sha256"))
            or not drift["plan_sha256"] or drift["plan_sha256"] != identity["plan_sha256"]
            or workload["panel_sha256"] != digest(args.panel)
            or set(drift["references"]) != {"vllm", "sglang"}
            or drift["prompts_sha256"] != hashlib.sha256(json.dumps(cases).encode()).hexdigest()):
        raise ValueError("deployment or workload differs from verified suite")
    prompts = questions(args.panel, args.source, args.converted_labels)
    with gzip.open(args.converted_labels or LABELS) as file:
        labels = json.load(file)
    if identity != check_package(args.source, args.pair/"pt2", audit, capacity=CAPACITY, profiled=True):
        raise ValueError("different frontend deployments")
    data = None
    for frontend in ("onnx", "pt2"):
        with score_channel(args.host, args.pair/frontend) as proc:
            def run(prompt, count):
                return query(proc, prompt, count, None)
            current = replay(run, cases, prompts, labels, drift["references"])
        if data is not None and data != current:
            raise ValueError("different frontend score traces")
        data = current
    return dict(workload=args.name, plan_sha256=identity["plan_sha256"], suite_sha256=digest(args.suite),
                host_sha256=setup["host_sha256"], frontends=["onnx", "pt2"], references=data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "pair", "source", "panel", "suite"):
        parser.add_argument(key, type=Path)
    parser.add_argument("name")
    parser.add_argument("--converted-labels", type=Path)
    print(json.dumps(capture(parser.parse_args()), allow_nan=False))
