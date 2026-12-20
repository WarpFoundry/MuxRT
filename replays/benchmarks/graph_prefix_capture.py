"""Privately capture fused append blocks through the first divergent decision."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from builders.graph.frontends import torch_graph
from .graph_baseline import check_package, digest, panel
from .graph_intermediates import instrument


def cases(report, prompts):
    if hashlib.sha256(json.dumps(prompts).encode()).hexdigest() != report["prompts_sha256"]:
        raise ValueError("prompt digest mismatch")
    runs = report["runs"]
    if [r["engine"] for r in runs] != ["muxrt", "vllm", "vllm", "muxrt"]:
        raise ValueError("expected ABBA panel")
    observations = []
    for a, b, c, d in zip(*(r["samples"] for r in runs), strict=True):
        i = a["case"]
        n, prompt = prompts[i]
        if (a["ids"] != d["ids"] or b["ids"] != c["ids"] or
                any(r["case"] != i or r["length"] != n or len(r["ids"]) != report["generated"]
                    for r in (a, b, c, d))):
            raise ValueError("unaligned or unstable generation")
        if a["ids"] == b["ids"]:
            continue
        step = next(j for j, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y)
        observations.append(dict(prompt_index=i, tokens=prompt+a["ids"][:step], step=step,
                                 native_id=a["ids"][step], baseline_id=b["ids"][step]))
    if not observations or [x["prompt_index"] for x in observations] != report["mismatched_cases"]:
        raise ValueError("missing or inconsistent divergent cases")
    return observations


def paired_cases(report):
    """Compare explicit paired trajectories without assuming a benchmark panel."""
    observations = []
    for i, case in enumerate(report["cases"]):
        prompt, native, baseline = (case[k] for k in ("prompt", "native", "baseline"))
        if (not all(type(seq) is list and seq for seq in (prompt, native, baseline))
                or len(native) != len(baseline)
                or any(type(x) is not int or x < 0 for seq in (prompt, native, baseline) for x in seq)):
            raise ValueError("invalid paired trajectory")
        for step, (a, b) in enumerate(zip(native, baseline)):
            if a != b:
                observations.append(dict(prompt_index=i, tokens=prompt+native[:step], step=step,
                                         native_id=a, baseline_id=b))
                break
    if not observations:
        raise ValueError("no divergent cases")
    return observations


def capture(args, root):
    report = json.loads(args.reference.read_bytes())
    if args.paired:
        observations = paired_cases(report)
        if digest(args.plan) != report["plan_sha256"]:
            raise ValueError("paired plan mismatch")
    else:
        observations = cases(report, panel(args.checkpoint, report["seed"]))
    worker = instrument(root, root/"values.bin", append=True)
    record(args, root, report, observations, worker)


def record(args, root, report, observations, worker):
    plan = json.loads(args.plan.read_bytes())
    trace = root/"values.bin"
    graph = torch_graph(args.source)
    folder = root/"audit"
    graph.package(folder, worker, plan=plan)
    if args.paired:
        identity = graph.identity()
        if identity != report["identity"]:
            raise ValueError("paired graph or weight mismatch")
    else:
        identity = check_package(args.checkpoint, folder, json.loads(args.audit.read_bytes()))
        if any(v != report["identity"][k] for k, v in identity.items() if k != "worker_sha256"):
            raise ValueError("capture differs from measured graph or checkpoint")
    target = json.loads((folder/"package/muxrt_model.json").read_bytes())["targets"]["cuda"]
    phases = target["execution_plan"]["tasks"]["forward"]["phases"]
    def physical(phase):
        return {n["id"]: n["op"].split(".")[0] for n in phases[phase]["nodes"]}
    ops = physical("prefill")
    if ops != physical("decode") or not plan.get("last_logits"):
        raise ValueError("expected symmetric append phases and last-row projection")
    deploy = folder/"deploy.json"
    env = dict(os.environ, MUXRT_CACHE=str(root/"cache"), MUXRT_GRAPH_TUNING="off")
    for key in ("MUXRT_MEASURE_WORKER_STEPS", "EDGE_MEASURE_WORKER_STEPS", "CUDA_INJECTION64_PATH"):
        env.pop(key, None)
    entry, = json.loads(subprocess.check_output([args.host, "resolve", deploy], env=env))["plans"]
    jobs = [dict(id=str(i), model="graph", task="forward",
                 input=dict(token_ids=item["tokens"][:len(item["tokens"])-item["step"]],
                            max_new_tokens=item["step"]+1)) for i, item in enumerate(observations)]
    command = [args.host.parent/"examples/stream_input", deploy, entry["id"], "--reuse"]
    data = subprocess.check_output(command, input="".join(json.dumps(x)+"\n" for x in jobs),
                                   env=env, text=True, timeout=300)
    for item, row in zip(observations, data.splitlines(), strict=True):
        prefix = item["tokens"][len(item["tokens"])-item["step"]:]
        if json.loads(row)["ok"]["token_ids"] != prefix+[item["native_id"]]:
            raise ValueError("instrumentation changed native trajectory")
    index = dict(version=2, graph_sha256=identity["graph_sha256"], weights_sha256=identity["weights_sha256"],
                 reference_sha256=digest(args.reference), values_sha256=digest(trace),
                 plan_sha256=digest(args.plan),
                 source_sha256=digest(args.source), worker_sha256=digest(worker), observations=observations,
                 nodes=[dict(source=graph.sources[f"n{i}"], op=node["op"], width=node["shape"][1],
                             physical=ops.get(f"n{i}")) for i, node in enumerate(graph.nodes)])
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    shutil.move(trace, args.output/"values.bin")
    (args.output/"index.json").write_text(json.dumps(index, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", action="store_true", help="use explicit trajectories instead of ABBA")
    for arg in ("host", "source", "plan"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("audit", type=Path, nargs="?")
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if any((p is None) != args.paired for p in (args.checkpoint, args.audit)):
        parser.error("checkpoint and audit are required only for ABBA")
    with tempfile.TemporaryDirectory() as tmp:
        capture(args, Path(tmp))
