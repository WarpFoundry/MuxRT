"""Collect padded full-forward scores before incremental graph planning."""
import argparse
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from builders.graph.batch import digest as graph_digest
from builders.graph.wire import channel, receive
from .graph_quality import CAPACITY, digest, questions


def capture(proc, prompts, capacity, vocab):
    rows = []
    for i, prompt in enumerate(prompts):
        if not 0 < len(prompt) <= capacity:
            raise ValueError("prompt outside forward capacity")
        pos = len(prompt)-1
        job = dict(id=str(i), model="graph", task="forward",
                   input=dict(token_ids=prompt+[0]*(capacity-len(prompt)), trace_score_row=pos))
        proc.stdin.write((json.dumps(job)+"\n").encode())
        proc.stdin.flush()
        reply, _ = receive(proc)
        result = reply.get("ok", {})
        scores = result.get("top_scores", [])
        if (reply.get("id") != str(i) or result.get("position") != pos
                or len(scores) != min(vocab, 8)
                or any(type(k) is not int or not 0 <= k < vocab or not math.isfinite(v) for k, v in scores)
                or len({k for k, _ in scores}) != len(scores)
                or scores != sorted(scores, key=lambda x: (-x[1], x[0]))):
            raise ValueError(f"invalid full-forward scores at row {i}")
        rows.append(result)
    return rows


def run(args):
    prompts = questions(args.panel, args.source, args.converted_labels)
    audit = json.loads(args.audit.read_bytes())
    env = dict(os.environ, MUXRT_MEASURE_WORKER_STEPS="bindings")
    for key in ("PYTHONPATH", "MUXRT_GRAPH_TUNING", "MUXRT_GRAPH_TUNING_SCOPE", "CUDA_INJECTION64_PATH"):
        env.pop(key, None)
    reports, mappings, sources = {}, {}, {}
    for fmt in ("onnx", "pt2"):
        folder = getattr(args, fmt)
        pkg = folder/"package"
        manifest = pkg/"muxrt_model.json"
        graph = json.loads(manifest.read_bytes())["targets"]["cuda"]["worker_options"]["graph"]
        capacity, vocab = graph["nodes"][-1]["shape"]
        mapping = folder/"mapping.json"
        if ("prefix" in graph or "generation" in graph or capacity != CAPACITY
                or graph["dtype"] != "bf16" or graph["nodes"][0]["op"] != "embedding"
                or graph_digest(graph) != audit["graph_sha256"]
                or json.loads(mapping.read_bytes())["graph_sha256"] != audit["graph_sha256"]
                or digest(pkg/"weights.bin") != audit["weights_sha256"]):
            raise ValueError("expected the audited full BF16 decoder")
        mappings[fmt] = digest(mapping)
        sources[fmt] = digest(args.exports/("decoder."+fmt))
        with TemporaryDirectory() as cache, channel(
                [args.host, "run", folder/"deploy.json"], env=dict(env, MUXRT_CACHE=cache)) as proc:
            reports[fmt] = dict(manifest=digest(manifest), worker=digest(pkg/"worker"),
                                rows=capture(proc, prompts, capacity, vocab))
    if reports["onnx"] != reports["pt2"] or len(set(mappings.values())) != 2:
        raise ValueError("full imports disagree or have identical mappings")
    return dict(panel=digest(args.panel), host=digest(args.host), sources=sources, mappings=mappings,
                audit=audit, capacity=CAPACITY, **reports["onnx"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "source", "panel", "exports", "audit", "onnx", "pt2"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--converted-labels", type=Path)
    print(json.dumps(run(parser.parse_args())))
