"""Compare native answer scores after withholding the final input token."""
import argparse
from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from builders.graph.wire import channel
from .graph_baseline import check_package, digest
from .graph_kv_replay import query
from .graph_quality import CAPACITY, questions


def capture(proc, prompts, frozen):
    records = []
    for i, (prompt, token) in enumerate(zip(prompts, frozen, strict=True)):
        whole, = query(proc, prompt, 1, None)
        if whole[0][0] != token:
            raise ValueError(f"native answer changed at row {i}")
        split, = query(proc, prompt, 1, None, split_last=True)
        records.append(dict(length=len(prompt), whole=whole, split=split))
    return records


@contextmanager
def score_channel(host, folder):
    with TemporaryDirectory() as cache:
        env = dict(os.environ, MUXRT_CACHE=cache, MUXRT_MEASURE_WORKER_STEPS="bindings")
        for key in ("MUXRT_GRAPH_TUNING", "MUXRT_GRAPH_TUNING_SCOPE", "MUXRT_CPU_PLACEMENT",
                    "CUDA_INJECTION64_PATH"):
            env.pop(key, None)
        with channel([host, "stream", folder/"deploy.json", "--reuse"], env=env) as proc:
            yield proc


def run(args):
    prompts = questions(args.panel, args.source, args.converted_labels)
    report = json.loads(gzip.decompress(args.answers.read_bytes()))
    identity = check_package(args.source, args.folder, json.loads(args.audit.read_bytes()),
                             capacity=CAPACITY, profiled=True)
    if report["panel_sha256"] != digest(args.panel):
        raise ValueError("different panel")
    for fmt in ("onnx", "pt2"):
        expected = report["identities"][fmt]
        if (dict(expected, worker_sha256=identity["worker_sha256"]) != identity or
                report["answers"][fmt] != report["answers"]["onnx"]):
            raise ValueError("different plan or frontend answers")
    with score_channel(args.host, args.folder) as proc:
        rows = capture(proc, prompts, report["answers"]["onnx"])
    return dict(identity=identity, host_sha256=digest(args.host), answers_sha256=digest(args.answers),
                panel_sha256=digest(args.panel), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "folder", "source", "panel", "audit", "answers"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--converted-labels", type=Path)
    print(json.dumps(run(parser.parse_args()), allow_nan=False))
