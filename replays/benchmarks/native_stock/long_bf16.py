"""Paired replay for irregular long BF16 prefills and aligned controls."""
import argparse
import gzip
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

from client_burst import memory_samples
from live_kv import digest
from prefix_groups import trial
from terminal_attention import jobs

LENGTHS = (513, 545, 641, 769, 833, 960, 961, 992, 993)


def schedule():
    for rep in range(14):
        offset = rep % len(LENGTHS)
        for n in LENGTHS[offset:] + LENGTHS[:offset]:
            yield n, rep, 8 if rep == 13 else 1


def collect(host, catalog, old, new, warm):
    config = json.loads(catalog.read_text())
    models = [p["model"] for p in config["plans"]]
    budget, = [v for k, v in config["devices"].items() if k.startswith("cuda:")]
    data = dict(host=digest(host), catalog=digest(catalog), models=models, old=digest(old),
                new=digest(new), warm=warm, runs=[])
    for arm in ("old", "new", "new", "old"):
        worker = new if arm == "new" else old
        for p in config["plans"]:
            p["release"]["worker"].update(source=str(worker.resolve()), sha256=data[arm])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "catalog.json"
            path.write_text(json.dumps(config))
            run = dict(arm=arm, results={})
            with subprocess.Popen([host, "run", path], text=True, stdin=subprocess.PIPE,
                                  env=dict(os.environ, MUXRT_CACHE=tmp),
                                  stdout=subprocess.PIPE, start_new_session=True) as proc:
                with memory_samples(proc, run, budget):
                    if warm:
                        run["warmup"] = [trial(proc, jobs(model, (64,), 0, 1)) for model in models]
                    for model in models:
                        run["results"][model] = [
                            trial(proc, jobs(model, (n,), rep, steps)) for n, rep, steps in schedule()]
                proc.stdin.close()
                if proc.wait():
                    raise ValueError("service failed")
            data["runs"].append(run)
            print(arm, run["gpu_memory"], flush=True)
    return data


def verify(data):
    if (data["new"] == data["old"] or len(data["models"]) != 2 or len(set(data["models"])) != 2
            or [r["arm"] for r in data["runs"]] != ["old", "new", "new", "old"]):
        raise ValueError("unexpected worker comparison")
    if data.get("warm", False):
        for run in data["runs"]:
            for sample, plan in zip(run["warmup"], data["models"], strict=True):
                row, = sample["rows"]
                event, = row["trace"]
                if (len(row["tokens"]) != 1 or not event["plan"].startswith(plan+"@")
                        or event["resources"]["cached_tokens"] != 64):
                    raise ValueError("missing model warmup")
    for model in data["models"]:
        ref = {}
        totals = []
        for run in data["runs"]:
            mem = run["gpu_memory"]
            if (mem["budget_mib"] != data["runs"][0]["gpu_memory"]["budget_mib"]
                    or not mem["active_samples"] or not 0 < mem["peak_bytes"] <= mem["budget_mib"] * 2**20):
                raise ValueError("missing memory samples or budget exceeded")
            times = {n: [] for n in LENGTHS}
            for key, sample in zip(schedule(), run["results"][model], strict=True):
                n, rep, steps = key
                row, = sample["rows"]
                if (row["id"] != "0" or len(row["tokens"]) != steps or sample["ns"] <= 0
                        or any(type(t) is not int or t < 0 for t in row["tokens"])
                        or len(row["trace"]) != steps or ref.setdefault(key, row["tokens"]) != row["tokens"]):
                    raise ValueError(f"changed output {model} {key}")
                for i, event in enumerate(row["trace"]):
                    if (event["phase"] != ("decode" if i else "prefill") or event["batch_width"] != 1
                            or event["tokens"] != 1 or event["resources"]["cached_tokens"] != n+i
                            or event["work"] != dict(unit="tokens", count=1 if i else n)):
                        raise ValueError("changed work or cache")
                if steps == 1:
                    times[n].append(sample["ns"]/1e6)
            print(model, run["arm"], *(round(median(v[3:]), 3) for v in times.values()))
            totals.append([[sum(sum(v[s]) for n, v in times.items() if ((n-1)%64 < 32) == eligible)
                            for s in (slice(0,1), slice(1,2), slice(2,3), slice(3,None), slice(None))]
                           for eligible in (True, False)])
        for a, b in ((0, 1), (3, 2)):
            for i, kind in enumerate(("partial", "control")):
                print(model, a, kind, *(round((y/x-1)*100, 2) for x,y in zip(totals[a][i], totals[b][i])))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--run", nargs=4, type=Path, metavar=("HOST", "CATALOG", "OLD", "NEW"))
    cli.add_argument("--warm", action="store_true")
    args = cli.parse_args()
    if args.run:
        args.output.write_bytes(gzip.compress(json.dumps(collect(*args.run, args.warm)).encode(), mtime=0))
    verify(json.loads(gzip.decompress(args.output.read_bytes())))
