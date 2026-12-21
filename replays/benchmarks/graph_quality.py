"""Replay frozen single-token questions with matching BF16 graph and reference settings."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from builders.graph.wire import channel, receive
from .graph_baseline import (bind_stream, check_package, check_sglang, check_vllm, digest, environment,
                             placement_state, reference_command, stream_command)

LABELS = Path(__file__).resolve().parents[1]/"evidence/agent-mix/channel/labels.json.gz"
CAPACITY = 640


def questions(path, source, converted=None):
    with gzip.open(LABELS) as f:
        labels = json.load(f)
    if converted is not None:
        with gzip.open(converted) as f:
            new = json.load(f)
        if (new["template"] != "plain-completion-v1" or new["original"] != labels["prefix"]
                or new["data"] != labels["data"] or new["rows"] != labels["rows"]
                or new["letters"].keys() != labels["letters"].keys()):
            raise ValueError("converted panel must retain the frozen questions and labels")
        labels = new
    if digest(path) != labels["prefix"] or digest(source/"tokenizer.json") != labels["tokenizer"]:
        raise ValueError("expected the frozen prefixed panel and matching tokenizer")
    panel = json.loads(path.read_bytes())
    if converted is not None and any(panel[k] != labels[k] for k in ("letters", "template", "tokenizer", "data", "original")):
        raise ValueError("converted panel metadata mismatch")
    rows = panel["rows"]
    prompts = [row.pop("tokens") for row in rows]
    if rows != labels["rows"] or any(not 0 < len(p) < CAPACITY for p in prompts):
        raise ValueError("changed question order, labels or capacity")
    return prompts


def packages(args):
    identities, graphs = {}, []
    for name in ("plain", "fused"):
        folder = getattr(args, name)
        audit = json.loads(getattr(args, name+"_audit").read_bytes())
        identities[name] = check_package(args.source, folder, audit, capacity=CAPACITY, profiled=True)
        manifest = json.loads((folder/"package/muxrt_model.json").read_bytes())
        graph = manifest["targets"]["cuda"]["worker_options"]["graph"]
        required = {"silu_mul", args.projection_fusion, "rms_rotary"} if name == "fused" else set()
        fields = {"silu_mul", "paired_gates", "parallel_linear", "rms_rotary", "residual_rms"}
        prefix = graph["prefix"]
        if fields.intersection(prefix) != required or not all(prefix[k] for k in required):
            raise ValueError("unexpected fusion policy")
        for key in required:
            del prefix[key]
        graphs.append(graph)
    if graphs[0] != graphs[1] or any(identities["plain"][k] != identities["fused"][k]
                                      for k in ("weights_sha256", "worker_sha256")):
        raise ValueError("different logical graphs, weights or workers")
    return identities


def frontend_pair(args):
    """Require the same executable artifact before sharing a timing panel."""
    identities, sources, mappings = {}, {}, {}
    if args.onnx.samefile(args.pt2):
        raise ValueError("expected independent deployments")
    for name, source in zip(("onnx", "pt2"), args.frontends, strict=True):
        if source.suffix != "." + name:
            raise ValueError("expected ONNX and Torch exports in order")
        folder = getattr(args, name)
        audit = json.loads(getattr(args, name+"_audit").read_bytes())
        identities[name] = check_package(args.source, folder, audit, capacity=CAPACITY, profiled=True)
        sources[name] = digest(source)
        mappings[name] = digest(folder/"mapping.json")
    if (identities["onnx"] != identities["pt2"] or len(set(sources.values())) != 2
            or len(set(mappings.values())) != 2):
        raise ValueError("expected distinct imports with identical deployment identities")
    return dict(comparison="frontends-v1", identities=identities, sources=sources, mappings=mappings)


def run(args, name, prompts, cache, *, scores=False):
    env = dict(os.environ, MUXRT_CACHE=cache, VLLM_NO_USAGE_STATS="1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1")
    for key in ("PYTHONPATH", "CUDA_INJECTION64_PATH", "MUXRT_GRAPH_TUNING", "MUXRT_GRAPH_TUNING_SCOPE",
                "MUXRT_MEASURE_WORKER_STEPS", "EDGE_MEASURE_WORKER_STEPS"):
        env.pop(key, None)
    native = name not in ("vllm", "sglang")
    if native:
        if scores:
            env["MUXRT_MEASURE_WORKER_STEPS"] = "bindings"
        deploy = getattr(args, name)/"deploy.json"
        turns = getattr(args, "turns", 1)
        command = stream_command(args, deploy, env)
    else:
        if name == "sglang" and "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        command = reference_command(name, args.source, 1, CAPACITY, env, capture=name == "vllm")
        if scores:
            command.append("--raw-scores")
    settings = None
    with channel(command, env=env, shutdown=60) as proc:
        if not native:
            settings, _ = receive(proc, 600)
            (check_sglang if name == "sglang" else check_vllm)(settings, capacity=CAPACITY, generated=1)
        def query(i):
            job = dict(id=str(i), model="graph", task="forward",
                       input=dict(token_ids=prompts[i], max_new_tokens=1))
            if scores and native:
                job["trace"] = True
                job["input"]["trace_top_scores"] = True
            if not native:
                job = [dict(id=str(i), input=dict(input_ids=prompts[i], max_new_tokens=1))]
            proc.stdin.write((json.dumps(job)+"\n").encode())
            proc.stdin.flush()
            result, _ = receive(proc)
            token, = result["ok"]["token_ids"]
            if (not native and result["id"] != str(i)) or type(token) is not int or token < 0:
                raise ValueError("invalid answer")
            if scores:
                if native:
                    ranked, = [op["top_scores"] for step in result["trace"]
                               for op in step["resources"]["operators"]
                               if "top_scores" in op and op["position"] == len(prompts[i])-1]
                else:
                    ranked, = result["ok"]["top_scores"]
                if len(ranked) != 8 or ranked[0][0] != token:
                    raise ValueError("raw score trace does not reproduce greedy selection")
                return token, ranked
            return token
        answers = [query(i) for i in range(len(prompts))]
        if native:
            settings = placement_state(proc.pid, args.cpu_placement, turns)
        for i in reversed(range(len(prompts))):
            if query(i) != answers[i]:
                raise ValueError(f"unstable answer for {i} on {name}")
    return answers, settings


def disagreements(answers, count):
    if (set(answers) != {"plain", "fused", "vllm"}
            or any(len(row) != count or any(type(t) is not int or t < 0 for t in row)
                   for row in answers.values())):
        raise ValueError("invalid answer panel")
    return [i for i, tokens in enumerate(zip(*answers.values(), strict=True)) if len(set(tokens)) > 1]


def capture(args):
    reference = getattr(args, "reference", "vllm")
    prompts = questions(args.panel, args.source, getattr(args, 'converted_labels', None))
    def snapshot():
        pair = (frontend_pair(args) if args.frontends else
                dict(projection_fusion=args.projection_fusion, identities=packages(args)))
        return dict(**pair, panel_sha256=digest(args.panel), **environment(args.host, args.source),
                    capacity=CAPACITY, orders=["forward", "reverse"])

    identity = snapshot()
    bind_stream(args, *identity["identities"].values())
    baseline = None
    if args.diagnose:
        raw = args.diagnose.read_bytes()
        baseline = json.loads(raw)
        report_digest = hashlib.sha256(raw).hexdigest()
        if any(baseline.get(k) != v for k, v in identity.items()):
            raise ValueError("diagnostic deployment or workload changed")
        indices = disagreements(baseline["answers"], len(prompts))
        rows = [dict(index=i, length=len(prompts[i])) for i in indices]
        prompts = [prompts[i] for i in indices]
        if not rows:
            return dict(answers_sha256=report_digest, rows=[])
    answers, placements = {}, {}
    for name in (*identity["identities"], reference):
        with tempfile.TemporaryDirectory() as cache:
            result, settings = run(args, name, prompts, cache, scores=baseline is not None)
        if name != reference:
            placements[name] = settings
        if baseline is None:
            answers[name] = result
        else:
            expected = baseline["reference"] if name == "vllm" else baseline["placements"][name]
            if settings != expected:
                raise ValueError(f"changed runtime for {name}")
            for row, (token, ranked) in zip(rows, result, strict=True):
                if token != baseline["answers"][name][row["index"]]:
                    raise ValueError(f"score capture changed {name} output")
                row[name] = ranked
        print(name, "verified in both orders", file=sys.stderr, flush=True)
    if snapshot() != identity:
        raise ValueError("deployment or environment changed during quality capture")
    if baseline is not None:
        return dict(answers_sha256=report_digest, rows=rows)
    return dict(**identity, placements=placements, reference_engine=reference, reference=settings, answers=answers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "source", "panel", "left", "left_audit", "right", "right_audit"):
        parser.add_argument(name, type=Path)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--projection-fusion", choices=("paired_gates", "parallel_linear"),
                            default="paired_gates", help="compare plain then fused deployments")
    parser.add_argument("--diagnose", type=Path, metavar="ANSWERS",
                        help="collect raw top-eight scores on all differing answers using the same deployment")
    parser.add_argument("--turns", type=int, choices=range(1, 17))
    parser.add_argument("--cpu-placement", choices=("inherit", "pair", "compact"))
    comparison.add_argument("--frontends", type=Path, nargs=2, metavar=("ONNX", "PT2"),
                        help="compare identical deployments in ONNX then Torch order instead of fusion variants")
    parser.add_argument("--converted-labels", type=Path, help="labels produced by graph_panel")
    parser.add_argument("--reference", choices=("vllm", "sglang"), default="vllm")
    args = parser.parse_args()
    if args.reference == "sglang" and args.diagnose:
        parser.error("raw score diagnostics require vLLM")
    if args.frontends:
        if args.diagnose:
            parser.error("--diagnose requires a fusion comparison")
        args.onnx, args.onnx_audit = args.left, args.left_audit
        args.pt2, args.pt2_audit = args.right, args.right_audit
    else:
        args.plain, args.plain_audit = args.left, args.left_audit
        args.fused, args.fused_audit = args.right, args.right_audit
    print(json.dumps(capture(args)))
