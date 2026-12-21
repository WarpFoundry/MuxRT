"""Compare two native workers on identical BF16 imports, with separate CUPTI probes."""
import argparse
import gzip
import json
import os
from pathlib import Path
import tempfile

from builders.graph.wire import channel, receive
from .graph_baseline import bind_stream, check_package, digest, environment, panel, run, summarize
from .graph_kv_replay import histories


def copies(host, folder, library, cases, root):
    path = root/"copies"
    path.write_text("")
    env = dict(os.environ, CUDA_INJECTION64_PATH=str(library), MUXRT_COPY_TRACE=str(path),
               MUXRT_CACHE=str(root/"cache"))
    for key in ("MUXRT_MEASURE_WORKER_STEPS", "EDGE_MEASURE_WORKER_STEPS",
                "MUXRT_GRAPH_TUNING", "MUXRT_GRAPH_TUNING_SCOPE"):
        env.pop(key, None)
    results = []
    with channel([host, "stream", folder/"deploy.json", "--reuse"], env=env) as proc:
        for i, prompt, expected in cases:
            for count in (1, len(expected)):
                data = dict(token_ids=prompt, max_new_tokens=count)
                job = dict(model="graph", task="forward", id=str(i), input=data)
                proc.stdin.write((json.dumps(job)+"\n").encode())
                proc.stdin.flush()
                reply, _ = receive(proc)
                sizes = list(map(int, path.read_text().splitlines()))
                path.write_text("")
                if not sizes or reply != dict(ok=dict(token_ids=expected[:count])):
                    raise ValueError("missing transfer trace or changed output")
                results.append(dict(case=i, length=len(prompt), generated=count, bytes=sizes))
    return results


def compare(args, root):
    ref = json.loads(gzip.decompress(args.reference.read_bytes()))
    frozen = list(histories(args.source, ref))
    cases = panel(args.source, ref["seed"])
    runs, traces, workers = [], {}, {}
    for name in ("onnx", "onnx-new", "pt2-new", "pt2"):
        folder = args.packages/name
        identity = check_package(args.source, folder, json.loads(args.audit.read_bytes()),
                                 capacity=ref["capacity"], profiled=True)
        worker = identity["worker_sha256"]
        if identity != dict(ref["identity"], worker_sha256=worker):
            raise ValueError("changed checkpoint, graph or deployment")
        engine = "muxrt" if name.endswith("-new") else "control"
        if workers.setdefault(engine, worker) != worker:
            raise ValueError("different worker across imports")
        options = argparse.Namespace(host=args.host, folder=folder, source=args.source,
                                     capacity=ref["capacity"])
        bind_stream(options, identity)
        row = run(options, "muxrt", cases, str(root/"cache"))
        if [s["ids"] for s in row["samples"]] != [ids for _, _, ids in frozen]:
            raise ValueError("changed generation")
        row.update(engine=engine, folder=name, worker_sha256=worker)
        runs.append(row)
    if len(set(workers.values())) != 2:
        raise ValueError("expected different workers")
    for row in runs:
        name = row["folder"]
        traces[name] = copies(args.host, args.packages/name, args.library, frozen[:3], root)
    if traces["onnx"] != traces["pt2"] or traces["onnx-new"] != traces["pt2-new"]:
        raise ValueError("inconsistent transfers across imports")
    return dict(**environment(args.host, args.source), reference_sha256=digest(args.reference),
                runs=runs, medians=summarize(runs, "control"), copies=traces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "packages", "source", "audit", "reference", "library"):
        parser.add_argument(key, type=Path)
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(compare(parser.parse_args(), Path(tmp)), indent=2, allow_nan=False))
