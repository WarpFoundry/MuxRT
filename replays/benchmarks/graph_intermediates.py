"""Capture unmodified BF16 node outputs for one-shot, teacher-forced prefix audits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from builders.graph.frontends import onnx_graph, torch_graph

ROOT = Path(__file__).resolve().parents[2]

# Only the private test build copies device outputs. Keep the production binary
# and its protocol free of filesystem paths and tensor inspection commands.
HOOK = """
    POSITION_CHECK
    std::vector<B> data(spec.elements());
    check(cudaMemcpy(data.data(), dst, spec.bytes(), cudaMemcpyDeviceToHost));
    std::ofstream file(TRACE_FILE, std::ios::binary | std::ios::app);
    uint64_t header[] = {POSITION_FIELDinst.index, spec.shape().at(0), spec.shape().at(1)};
    file.write(reinterpret_cast<const char*>(header), sizeof(header));
    file.write(reinterpret_cast<const char*>(data.data()), spec.bytes());
    require(bool(file), "failed to write BF16 observation");
"""


def instrument(root, trace, *, append=False):
    guard = 'if (f.position != 0) throw std::runtime_error("expected a single prompt block");'
    hook = HOOK.replace("POSITION_CHECK", "" if append else guard)
    hook = hook.replace("POSITION_FIELD", "f.position, " if append else "")
    source = root/"extensions/graph-cuda"
    shutil.copytree(ROOT/"extensions/graph-cuda", source)
    (root/"src").symlink_to(ROOT/"src", target_is_directory=True)
    worker = source/"worker.cu"
    code = worker.read_text()
    # Only instrument synchronous launches. A CUDA graph replay would skip
    # this host hook and leave a partial observation stream.
    marker = """if (!step_fence || !step_fence->streaming()) {
                    inst.launch(f,spec,dst);"""
    if code.count(marker) != 1:
        raise ValueError("missing unique instruction dispatch")
    guard = 'require(!step_fence || !step_fence->streaming(), "cannot capture streaming CUDA graphs");'
    worker.write_text(code.replace(marker, guard + "\n                " + marker +
                                   hook.replace("TRACE_FILE", json.dumps(str(trace)))))
    target = root/"worker"
    subprocess.run(["sh", "extensions/graph-cuda/build.sh", target], cwd=root, check=True)
    return target


def observations_for(args, report):
    if args.select == "token_cases":
        rows = report["token_cases"]
        if not isinstance(rows, list) or not rows:
            raise ValueError("expected explicit prefix cases")
        for row in rows:
            if (not isinstance(row, dict) or not isinstance(row.get("tokens"), list) or not row["tokens"]
                    or any(type(n) is not int or n < 0 for n in row["tokens"])
                    or any(type(row.get(k)) is not int or row[k] < 0
                           for k in ("step", "prompt_index", "reference_id", "native_id"))
                    or row["step"] >= len(row["tokens"])):
                raise ValueError("invalid explicit prefix")
        return rows
    if args.checkpoint is None:
        raise ValueError("text cases require a tokenizer checkpoint")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    observations = []
    for mismatch in report[args.select]:
        i, step = mismatch["prompt_index"], mismatch["step"]
        case = report["cases"][i]
        tokens = tokenizer.encode(case["prompt"])+case["reference"][:step]
        if case["reference"][step] != mismatch["reference_id"]:
            raise ValueError("inconsistent reference prediction")
        observations.append(dict(prompt_index=i, step=step, tokens=tokens,
                                 reference_id=mismatch["reference_id"], native_id=mismatch["native_id"]))
    if not observations:
        raise ValueError("no divergent prefixes in report")
    return observations


def capture(args, root):
    report = json.loads(args.reference.read_bytes())
    observations = observations_for(args, report)
    source = torch_graph(args.source)
    identity = source.identity()
    if any(report[key] != value for key, value in identity.items()):
        raise ValueError("report and graph differ")
    graph = source
    if args.onnx:
        graph = onnx_graph(args.onnx)
        if graph.identity() != identity:
            raise ValueError("cannot align different logical graphs or weights")
    trace = root/"values.bin"
    worker = instrument(root, trace)
    record(args, root, worker, trace, report, observations, source, graph, identity)


def record(args, root, worker, trace, report, observations, source, graph, identity):
    graph.package(root/"base", worker)
    subprocess.run([sys.executable, "-I", args.planner, root/"base", root/"plan.json",
                    "--greedy", "--no-fusion", "--all-logits"], check=True)
    plan = json.loads((root/"plan.json").read_bytes())
    if max(len(item["tokens"]) for item in observations) > plan.get("prefill_rows", 0):
        raise ValueError("each diagnostic prefix must fit in one prompt block")
    graph.package(root/"audit", worker, plan=plan)
    deploy = root/"audit/deploy.json"
    env = dict(os.environ, MUXRT_CACHE=str(root/"cache"))
    jobs = [dict(id=str(i), model="graph", task="forward",
                 input=dict(token_ids=item["tokens"], max_new_tokens=1)) for i, item in enumerate(observations)]
    command = [args.host, "stream", deploy, "--reuse"]
    data = subprocess.check_output(command, input="".join(json.dumps(x)+"\n" for x in jobs),
                                   env=env, text=True, timeout=180)
    for item, row in zip(observations, data.splitlines(), strict=True):
        if json.loads(row)["ok"]["token_ids"] != [item["native_id"]]:
            raise ValueError("unfused capture changed native prediction")
    index = dict(version=1, **identity, selection=args.select,
                 reference_arithmetic=report.get("reference_arithmetic", {"mode": "default"}),
                 values_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                 source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                 worker_sha256=hashlib.sha256(worker.read_bytes()).hexdigest(), observations=observations,
                 nodes=[dict(source=source.sources[f"n{i}"], op=node["op"], width=node["shape"][1])
                        for i, node in enumerate(graph.nodes)])
    if args.onnx:
        index["onnx_sha256"] = hashlib.sha256(args.onnx.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.move(trace, args.output/"values.bin")
    (args.output/"index.json").write_text(json.dumps(index, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("host", "source", "planner"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--onnx", type=Path, help="capture an ONNX import matching the Torch graph and weights")
    parser.add_argument("--select", choices=("top1_mismatches", "largest_errors", "token_cases"), default="top1_mismatches")
    with tempfile.TemporaryDirectory() as tmp:
        capture(parser.parse_args(), Path(tmp))
