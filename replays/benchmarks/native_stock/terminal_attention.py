"""Pair unshared BF16 prefills with a separate CUDA 13 kernel replay."""
import argparse
import gzip
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic_ns, sleep

from client_burst import memory_samples
from live_kv import digest
from prefix_groups import trial

SHAPES = ((255,), (256,), (512,), (960,), (480, 480), (120, 120, 120), (120,) * 4)
ORDER = ("old", "new", "new", "old")


def schedule(profile):
    for rep in range(5 if profile else 10):
        for shape in SHAPES[rep % len(SHAPES):] + SHAPES[:rep % len(SHAPES)]:
            yield shape, rep, 8 if rep == 9 else 1


def jobs(model, shape, rep, steps):
    lengths = list(shape)
    if len(shape) > 1:
        # Same cached decision, different terminal offsets.
        lengths[0] += rep % 7
        lengths[-1] -= rep % 7
    result = []
    for i, n in enumerate(lengths):
        ids = [11+i, 22+rep] + [33+(j*13+rep*7+i) % 211 for j in range(n-2)]
        result.append(dict(id=str(i), model=model, task="generate", trace=True,
                           input=dict(input_ids=ids, max_new_tokens=steps)))
    return result


def attention_logs(folder):
    rows = []
    for path in folder.glob("*.tsv"):
        for line in path.read_text().splitlines():
            a, b, x, threads, name = line.split()
            if "bf16_detail7span128" in name or "bf16_detail7forward" in name:
                rows.append([int(a), int(b), int(x), int(threads), name])
    return sorted(rows)


def collect(host, catalog, old, new, library):
    config = json.loads(catalog.read_text())
    models = [p["model"] for p in config["plans"]]
    budget, = [v for k, v in config["devices"].items() if k.startswith("cuda:")]
    data = dict(host=digest(host), catalog=digest(catalog), models=models, old=digest(old),
                new=digest(new), library=digest(library), runs=[])
    for index, arm in enumerate(ORDER + ("old", "new")):
        profile = index >= len(ORDER)
        worker = new if arm == "new" else old
        for p in config["plans"]:
            p["release"]["worker"].update(source=str(worker.resolve()), sha256=data[arm])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "catalog.json"
            path.write_text(json.dumps(config))
            env = os.environ.copy()
            env.pop("CUDA_INJECTION64_PATH", None)
            if profile:
                env.update(CUDA_INJECTION64_PATH=str(library.resolve()), MUXRT_TRACE_DIR=tmp)
            run = dict(arm=arm, profile=profile, results={})
            with subprocess.Popen([host, "run", path], env=env, text=True, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, start_new_session=True) as proc:
                with memory_samples(proc, run, budget):
                    for model in models:
                        samples = run["results"][model] = []
                        for args in schedule(profile):
                            batch = jobs(model, *args)
                            start = monotonic_ns()
                            sample = trial(proc, batch)
                            sample.update(start=start, end=monotonic_ns())
                            samples.append(sample)
                if profile:
                    sleep(.4)
                proc.stdin.close()
                if proc.wait():
                    raise ValueError("worker failed")
            if profile:
                activity = attention_logs(Path(tmp))
                for samples in run["results"].values():
                    for sample in samples:
                        sample["attention"] = [a for a in activity if sample["start"] <= a[0] < sample["end"]]
            data["runs"].append(run)
            print(arm, profile, run["gpu_memory"], flush=True)
    return data


def verify(data):
    order = [(a, False) for a in ORDER] + [("old", True), ("new", True)]
    if (data["old"] == data["new"] or len(data["models"]) != 2 or len(set(data["models"])) != 2
            or [(r["arm"], r["profile"]) for r in data["runs"]] != order):
        raise ValueError("invalid run order or identity")
    for model in data["models"]:
        ref = {}
        layers = None
        for run in data["runs"]:
            mem = run["gpu_memory"]
            if (mem["budget_mib"] != data["runs"][0]["gpu_memory"]["budget_mib"]
                    or not mem["active_samples"] or not 0 < mem["peak_bytes"] <= mem["budget_mib"] * 2**20):
                raise ValueError("memory samples missing or over budget")
            profile = run["profile"]
            times = {s: [] for s in SHAPES}
            for params, sample in zip(schedule(profile), run["results"][model], strict=True):
                shape, rep, steps = params
                width = len(shape)
                if not 0 < sample["ns"] <= sample["end"] - sample["start"]:
                    raise ValueError("invalid client interval")
                turns = set()
                for job, row in zip(jobs(model, *params), sample["rows"], strict=True):
                    key = (params, job["id"])
                    if (job["id"] != row["id"] or len(row["tokens"]) != steps
                            or any(type(t) is not int or t < 0 for t in row["tokens"])
                            or len(row["trace"]) != steps or ref.setdefault(key, row["tokens"]) != row["tokens"]):
                        raise ValueError(f"changed output {model} {key}")
                    n = len(job["input"]["input_ids"])
                    for i, event in enumerate(row["trace"]):
                        if (event["batch_width"] != width or event["tokens"] != 1
                                or event["phase"] != ("decode" if i else "prefill")
                                or event["resources"]["cached_tokens"] != n+i
                                or event["work"] != dict(unit="tokens", count=1 if i else n)):
                            raise ValueError(f"unexpected step {event}")
                    turns.add(row["trace"][0]["turn"])
                if len(turns) != 1:
                    raise ValueError("split opening")
                if profile:
                    kernels = sample["attention"]
                    if not kernels or any(not sample["start"] <= a < b <= sample["end"]
                                          for a, b, *_ in kernels):
                        raise ValueError("missing or invalid activity")
                    span = "span128" in kernels[0][-1]
                    family = "bf16_detail7span128" if span else "bf16_detail7forward"
                    if any(family not in k[-1] for k in kernels):
                        raise ValueError("mixed or missing prefill kernel family")
                    groups = 2 if span and width > 2 else 1
                    selected = run["arm"] == "new" and rep > 0 and sum(shape) >= 256
                    if layers is None:
                        layers = len(kernels)
                    last = 1 if selected else groups
                    if (len(kernels) != (layers-1)*groups + last or layers < 2
                            or [i for i, k in enumerate(kernels) if "TerminalQueries" in k[-1]]
                            != ([len(kernels)-1] if selected else [])):
                        raise ValueError(f"unexpected terminal launches {model} {params} {len(kernels)}")
                    if selected and ((span and kernels[-1][2] != width)
                                     or (not span and kernels[-1][3] != 32)):
                        raise ValueError("invalid terminal launch shape")
                    if rep:
                        times[shape].append(sum(b-a for a, b, *_ in kernels[-last:])/1000)
                elif rep and steps == 1:
                    times[shape].append(sample["ns"]/1e6)
            print(model, run["arm"], "attention_us" if profile else "client_ms",
                  *(round(median(v), 3) for v in times.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", nargs=5, type=Path, metavar=("HOST", "CATALOG", "OLD", "NEW", "LIBRARY"))
    args = parser.parse_args()
    if args.run:
        args.output.write_bytes(gzip.compress(json.dumps(collect(*args.run)).encode(), mtime=0))
    verify(json.loads(gzip.decompress(args.output.read_bytes())))
