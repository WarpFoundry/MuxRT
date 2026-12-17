"""Replay a shared prefix with unrelated peers in a four-request BF16 opening."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from client_burst import memory_samples
from live_kv import digest

CASES = ("distinct", "all", "last-three", "second-fourth")
ORDER = (("old", 0), ("new", 0), ("new", 0), ("old", 0), ("old", 5), ("new", 5))


def requests(model, case, rep, steps):
    jobs = []
    for i, length in enumerate((122, 117, 120, 124)):
        shared = case == "all" or (case == "last-three" and i > 0) or (case == "second-fourth" and i in (1, 3))
        prefix = [41 + rep, 55, 42, 91] * 24 if shared else [11 + i, 23 + rep, 17, 99] * 24
        tokens = prefix + [150 + i] + [33 + i] * (length - 97)
        jobs.append(dict(id=str(i), model=model, task="generate", trace=True,
                         input=dict(input_ids=tokens, max_new_tokens=steps)))
    return jobs


def trial(proc, jobs):
    line = json.dumps(jobs) + "\n"
    start = perf_counter_ns()
    proc.stdin.write(line)
    proc.stdin.flush()
    replies = [proc.stdout.readline() for _ in jobs]
    ns = perf_counter_ns() - start
    rows = sorted(map(json.loads, replies), key=lambda r: r["id"])
    if any("error" in r for r in rows):
        raise ValueError(str(rows)[:500])
    return dict(ns=ns, rows=[dict(id=r["id"], tokens=r["ok"]["token_ids"], trace=r["trace"])
                             for r in rows])


def schedule(sliced):
    if sliced:
        for case in CASES[2:]:
            yield case, 9, 16
        return
    for rep in range(9):
        for case in CASES[rep % 4:] + CASES[:rep % 4]:
            yield case, rep, 1
    for case in CASES:
        yield case, 9, 16


def collect(host, catalog, old, new):
    config = json.loads(catalog.read_text())
    models = [p["model"] for p in config["plans"]]
    report = dict(models=models, host=digest(host), catalog=digest(catalog),
                  old=digest(old), new=digest(new), runs=[])
    budget, = [v for k, v in config["devices"].items() if k.startswith("cuda:")]
    if "step_slice_ms" in config:
        raise ValueError("need an unsliced catalog")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "catalog.json"
        for arm, ms in ORDER:
            if ms:
                config["step_slice_ms"] = ms
            worker = old if arm == "old" else new
            for plan in config["plans"]:
                plan["release"]["worker"].update(source=str(worker.resolve()), sha256=report[arm])
            path.write_text(json.dumps(config))
            run = dict(arm=arm, slice_ms=ms, results={})
            with subprocess.Popen([host, "run", path], text=True, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, start_new_session=True) as proc:
                with memory_samples(proc, run, budget):
                    for model in models:
                        run["results"][model] = [trial(proc, requests(model, *args))
                                                 for args in schedule(ms)]
                proc.stdin.close()
                if proc.wait():
                    raise ValueError("service exited unsuccessfully")
            report["runs"].append(run)
            print(arm, ms, run["gpu_memory"], flush=True)
    return report


def verify(data):
    if (data["old"] == data["new"] or len(data["models"]) != 2 or len(set(data["models"])) != 2
            or tuple((r["arm"], r["slice_ms"]) for r in data["runs"]) != ORDER):
        raise ValueError("invalid comparison")
    for model in data["models"]:
        ref = {}
        for run in data["runs"]:
            mem = run["gpu_memory"]
            if (mem["budget_mib"] != data["runs"][0]["gpu_memory"]["budget_mib"]
                    or not mem["active_samples"] or not 0 < mem["peak_bytes"] <= mem["budget_mib"] * 2**20):
                raise ValueError("missing memory samples or budget exceeded")
            ms = run["slice_ms"]
            times = {case: [] for case in CASES}
            for params, sample in zip(schedule(ms), run["results"][model], strict=True):
                case, rep, steps = params
                first = []
                for job, row in zip(requests(model, *params), sample["rows"], strict=True):
                    length = len(job["input"]["input_ids"])
                    if (not row["trace"] or job["id"] != row["id"] or len(row["tokens"]) != steps
                            or any(type(t) is not int or t < 0 for t in row["tokens"]) or sample["ns"] <= 0):
                        raise ValueError("unexpected response")
                    key = (params, job["id"])
                    if ref.setdefault(key, row["tokens"]) != row["tokens"]:
                        raise ValueError(f"changed tokens {model} {key} {run['arm']}")
                    first.append(row["trace"][0]["turn"])
                    trace = row["trace"]
                    if trace[0]["batch_width"] != 4:
                        raise ValueError("opening width")
                    if ms:
                        if trace[0]["phase"] != "prefill_layers":
                            raise ValueError("missing interruption")
                        layers = 0
                        while trace and trace[0]["phase"] == "prefill_layers":
                            event, *trace = trace
                            if (event["tokens"] or event["resources"]["cached_tokens"]
                                    or event["resources"]["completed_layers"] <= layers):
                                raise ValueError("bad partial commit")
                            layers = event["resources"]["completed_layers"]
                        if not trace or trace[0]["batch_width"] != 1:
                            raise ValueError("expected independent resume")
                    if len(trace) != steps:
                        raise ValueError("unexpected step count")
                    for i, event in enumerate(trace):
                        if (event["phase"] != ("decode" if i else "prefill")
                                or event["resources"]["cached_tokens"] != length+i
                                or event["work"] != dict(unit="tokens", count=1 if i else length)
                                or event["tokens"] != 1 or (not ms and event["batch_width"] != 4)):
                            raise ValueError(f"unexpected step {event}")
                if len(set(first)) != 1:
                    raise ValueError("split opening")
                if rep and steps == 1:
                    times[case].append(sample["ns"]/1e6)
            metrics = ["independent resume verified"] if ms else [round(median(times[c]), 3) for c in CASES]
            print(model, run["arm"], mem["peak_bytes"] / 2**20, *metrics)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--run", nargs=4, type=Path, metavar=("HOST", "CATALOG", "OLD", "NEW"))
    args = cli.parse_args()
    if args.run:
        args.path.write_bytes(gzip.compress(json.dumps(collect(*args.run)).encode(), mtime=0))
    verify(json.loads(gzip.decompress(args.path.read_bytes())))
