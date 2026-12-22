"""Measure single-session decode branches and check paired profiler receipts."""
import gzip
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import sys
from tempfile import TemporaryDirectory

from builders.graph.wire import channel
from replays.benchmarks.graph_baseline import digest, request

ORDER = (("onnx", "serial"), ("onnx", "worker"), ("pt2", "worker"), ("pt2", "serial"))
LENGTHS = (16, 512)


def run(root, name):
    host = root/"bin/muxrt"
    profiles = {f"{ext}-{n}": json.loads((root/f"{name}.{ext}{n}.json").read_bytes())
                for ext in ("pt2", "onnx") for n in LENGTHS}
    hashes = {key: digest(root/key) for key in ("serial", "worker", "activity.so", "bin/muxrt")}
    runs = []
    for ext, worker in ORDER:
        package = root/f"{name}.{ext}-package"
        with TemporaryDirectory(dir=root) as tmp:
            trial = Path(tmp)/"trial"
            shutil.copytree(package, trial, copy_function=os.link, ignore=shutil.ignore_patterns("worker"))
            shutil.copy(root/worker, trial/"package/worker")
            env = dict(os.environ, MUXRT_CACHE=str(Path(tmp)/"cache"))
            for key in ("CUDA_INJECTION64_PATH", "MUXRT_MEASURE_WORKER_STEPS", "MUXRT_CPU_PLACEMENT",
                        "MUXRT_GRAPH_TUNING", "MUXRT_GRAPH_TUNING_SCOPE", "AXONMILL_ACTIVITY"):
                env.pop(key, None)
            with channel([host, "stream", trial/"deploy.json", "--reuse"], env=env) as proc:
                samples = [dict(length=n, **request(proc, True, list(range(n)), str(i)))
                           for i, n in enumerate(LENGTHS*12)]
        runs.append(dict(ext=ext, worker=worker, samples=samples))
    return dict(files=hashes, profiles=profiles, runs=runs)


def check(data):
    profiles = data["profiles"]
    reference = profiles["onnx-16"]
    for key, row in profiles.items():
        if (row["host_sha256"] != data["files"]["bin/muxrt"] or row["worker_sha256"] != data["files"]["worker"]
                or row["prompt_tokens"] != int(key.split("-")[1]) or row["decode_steps"] != 15
                or any(row[k] != reference[k] for k in ("plan_sha256", "graph_sha256", "weights_sha256", "direct_stream"))):
            raise ValueError("different deployments")
        dec = row["decode"]
        req = dec["mean_request"]
        union = req["kernel_union_us"]
        overlaps = req["overlap_by_kernels_us"]
        extra = sum(k.count("+")*t for k, t in overlaps.items())
        if (not math.isclose(union+extra, sum(req["kernel_us"].values()))
                or not math.isclose(req["span_us"], union+15*dec["mean_gap_us"]+req["inter_step_gap_us"])
                or not math.isclose(sum(overlaps.values()), req["overlap_us"])
                or not 0 < req["overlap_us"] <= union <= req["span_us"]):
            raise ValueError("invalid interval partition")
    results = {}
    for (ext, worker), trial in zip(ORDER, data["runs"], strict=True):
        if (ext, worker) != (trial["ext"], trial["worker"]):
            raise ValueError("order mismatch")
        for n, row in zip(LENGTHS*12, trial["samples"], strict=True):
            if row["length"] != n or row["ids"] != profiles[f"onnx-{n}"]["generated"] or row["ids"] != profiles[f"pt2-{n}"]["generated"]:
                raise ValueError("generation mismatch")
        for n in LENGTHS:
            values = [s["remaining_ms"] for s in trial["samples"][8:] if s["length"] == n]
            results.setdefault(f"{ext}-{n}", {})[worker] = median(values)
    return results


if __name__ == "__main__":
    for model in ("smol", "qwen"):
        folder = Path(sys.argv[1]).resolve() if len(sys.argv) == 2 else Path(__file__).parent
        path = folder/(model+".json.gz")
        if len(sys.argv) == 2:
            data = run(folder, model)
            check(data)
            with path.open("xb") as out:
                out.write(gzip.compress(json.dumps(data).encode(), mtime=0))
        paths = [path] if len(sys.argv) == 2 else [path, folder/"repeat"/path.name]
        first = None
        for index, source in enumerate(paths):
            data = json.loads(gzip.decompress(source.read_bytes()))
            identity = (data["files"], {key: (value["plan_sha256"], value["generated"])
                                        for key, value in data["profiles"].items()})
            if index and first != identity:
                raise ValueError("repeat changed execution or output")
            first = identity
            for case, row in check(data).items():
                print(index+1, model, case, round(row["serial"], 3), round(row["worker"], 3),
                      round(100*(1-row["worker"]/row["serial"]), 2))
