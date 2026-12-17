"""Check exact-length BF16 qualification across a shared timing bucket and restart."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic_ns, sleep

from interleaved_timings import unpack
from live_kv import digest
from prefix_groups import trial
from terminal_attention import jobs

LENGTHS = (960, 961, 962, 992)
TAG = "muxrt-kernel-v1/128/4/3/bf16-short-v6/"


def collect(host, catalog, worker, library):
    config = json.loads(catalog.read_text())
    models = [p["model"] for p in config["plans"]]
    data = dict(host=digest(host), worker=digest(worker), catalog=digest(catalog),
                library=digest(library), models=models, runs=[])
    for p in config["plans"]:
        p["release"]["worker"].update(source=str(worker.resolve()), sha256=data["worker"])
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root/"catalog.json"
        path.write_text(json.dumps(config))
        for repeat in range(2):
            out = root/str(repeat)
            out.mkdir()
            env = dict(os.environ, MUXRT_CACHE=tmp, CUDA_INJECTION64_PATH=str(library.resolve()),
                       MUXRT_TRACE_DIR=str(out))
            with subprocess.Popen([host, "run", path], text=True, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, env=env) as proc:
                events = []
                for model in models:
                    for rep in range(5):
                        for n in LENGTHS:
                            batch = jobs(model, (n,), rep, 1)
                            start = monotonic_ns()
                            result = trial(proc, batch)
                            events.append([model, n, rep, start, monotonic_ns(), result["rows"][0]["tokens"]])
                print(json.dumps({"instances": True}), file=proc.stdin, flush=True)
                states = json.loads(proc.stdout.readline())["instances"]
                hits = [v["load_report"]["kernel_timings_restored"]["direct"] for v in states.values()]
                sleep(.4)
                proc.stdin.close()
                if proc.wait():
                    raise ValueError("service failed")
            activity = []
            for f in out.glob("*.tsv"):
                for line in f.read_text().splitlines():
                    a, b, x, threads, name = line.split()
                    if "compare_projection" in name:
                        kind = "check"
                    elif "GemmShapeILi32ELi128ELi32EE" in name:
                        kind = "tile"
                    elif "cutlass_80_tensorop_bf16" in name:
                        kind = "reference"
                    else:
                        continue
                    activity.append([int(a), int(b), kind])
            tables = []
            for f in (root/"kernel-timings").glob("*.bin"):
                raw = f.read_bytes()
                if raw[8:].startswith(TAG.encode()):
                    tables.append(unpack(raw, 3))
            data["runs"].append(dict(hits=hits, events=events, tables=tables, activity=sorted(activity)))
    return data


def verify(data):
    models = data["models"]
    if len(data["runs"]) != 2 or len(models) != 2 or len(set(models)) != 2:
        raise ValueError("expected two models and a restart")
    schedule = [(m, n, rep) for m in models for rep in range(5) for n in LENGTHS]
    ref = {}
    for repeat, run in enumerate(data["runs"]):
        if run["hits"] != [bool(repeat)]*2 or len(run["tables"]) != 2:
            raise ValueError("unexpected direct timing reuse")
        for table in run["tables"]:
            if (not table["tag"].startswith(TAG) or table["worker"] != data["worker"]
                    or len(table["timings"]) != 512):
                raise ValueError("wrong worker or timing format")
            for bucket in {120, 123}:
                for a, b, c, _, _ in table["timings"][bucket*4:bucket*4+4]:
                    if not (a > 0 and b > 0 and c == -1):
                        raise ValueError("missing comparison")
        last = checks = tiles = 0
        for key, event in zip(schedule, run["events"], strict=True):
            m, n, rep, start, end, output = event
            if ((m, n, rep) != key or not last < start < end or len(output) != 1
                    or type(output[0]) is not int or output[0] < 0 or ref.setdefault(key, output) != output):
                raise ValueError("changed input order, timing or token")
            last = end
            kinds = [kind for a, b, kind in run["activity"] if start <= a < b <= end]
            if not kinds:
                raise ValueError("missing activity")
            count = kinds.count("check")
            selected = kinds.count("tile")
            if rep == 1 and n != 960:
                if (not repeat and count != 4) or count > 4 or selected != count:
                    raise ValueError("unexpected qualification")
            elif count or ((rep == 0 or n == 960) and selected):
                raise ValueError("unexpected comparison or speculative launch")
            checks += count
            if rep >= 2:
                tiles += selected
        if not checks or not tiles:
            raise ValueError("no numerical checks or timed tiles observed")
        print("restart", repeat, "checks", checks, "later tile launches", tiles)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--run", nargs=4, type=Path, metavar=("HOST", "CATALOG", "WORKER", "LIBRARY"))
    args = cli.parse_args()
    if args.run:
        args.output.write_bytes(gzip.compress(json.dumps(collect(*args.run)).encode(), mtime=0))
    verify(json.loads(gzip.decompress(args.output.read_bytes())))
