"""Compare plain, counted and CUDA-event submissions on a frozen graph plan."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from builders.graph.frontends import LOADERS
from builders.graph.wire import channel
from .graph_baseline import LENGTHS, NEW, digest, request


def run(host, deploy, mode, cases, root):
    log = root/mode
    env = dict(os.environ, MUXRT_CACHE=str(root/"cache"), MUXRT_SUBMIT_LOG=str(log))
    for name in ("MUXRT_MEASURE_WORKER_STEPS", "MUXRT_GRAPH_TUNING", "MUXRT_SUBMIT_EVENTS",
                 "CUDA_INJECTION64_PATH", "MUXRT_CPU_PLACEMENT"):
        env.pop(name, None)
    if mode == "events":
        env["MUXRT_SUBMIT_EVENTS"] = "1"
    rows = []
    with channel([host, "stream", deploy, "--reuse"], env=env) as proc:
        for i, (prompt, stop) in enumerate(cases):
            reply = request(proc, True, prompt, str(i), stop_ids=[0] if stop else None)
            rows.append(dict(length=len(prompt), stop=stop, **reply))
    if mode != "plain":
        for row, line in zip(rows, log.read_text().splitlines(), strict=True):
            row.update(json.loads(line))
    return rows


def summarize(runs):
    if set(runs) != {"plain", "counts", "events"}:
        raise ValueError("missing control")
    if len(runs["plain"]) != 18*len(LENGTHS):
        raise ValueError("wrong number of requests")
    groups = {}
    ids = {}
    for i, (base, counts, events) in enumerate(zip(runs["plain"], runs["counts"], runs["events"], strict=True)):
        n = LENGTHS[i % len(LENGTHS)]
        if (base["length"] != n or base["stop"] != bool((i//len(LENGTHS)) % 2)
                or len(base["ids"]) != NEW or base["ids"] != ids.setdefault(n, base["ids"])):
            raise ValueError("panel or stop control changed")
        times = events["us"]
        if (set(times) != {"capture", "update", "build", "launch", "stop", "read", "gpu", "gap"}
                or any(not math.isfinite(t) or t < 0 for t in times.values())
                or not times["gpu"] or bool(times["stop"]) != base["stop"]
                or times["read"] > events["remaining_ms"]*1000):
            raise ValueError("invalid decode timing")
        for row in (counts, events):
            if any(row[key] != base[key] for key in ("ids", "stop", "length")):
                raise ValueError("probe changed output or workload")
            if (row["captures"] != NEW-1 or row["launches"] != NEW-1
                    or row["updates"] != NEW-1-int(i == 0) or row["builds"] != int(i == 0)
                    or row["stops"] != (NEW-2 if row["stop"] else 0)):
                raise ValueError(f"unexpected submission path {row}")
        if i >= 2*len(LENGTHS):
            key = f'{base["length"]}-{"stop" if base["stop"] else "free"}'
            groups.setdefault(key, []).append(dict(**events["us"], plain_ms=base["remaining_ms"],
                                                   counts_ms=counts["remaining_ms"], events_ms=events["remaining_ms"]))
    if len(groups) != 2*len(LENGTHS) or any(len(rows) != 8 for rows in groups.values()):
        raise ValueError("incomplete panel")
    return {k: {f: median(row[f] for row in rows) for f in rows[0]} for k, rows in groups.items()}


def measure(args):
    plan = json.load(gzip.open(args.trials))["plans"]["combined_contiguous"]
    plan["decode_graph"] = True
    cases = [(list(range(n)), stop) for _ in range(9) for stop in (False, True) for n in LENGTHS]
    runs = {}
    identity = None
    for ext, modes in ((".onnx", ("plain",)), (".pt2", ("counts", "events"))):
        graph = LOADERS[ext](args.exports/("decoder"+ext))
        current = graph.identity()
        if identity is not None and identity != current:
            raise ValueError("frontend identity mismatch")
        identity = current
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"deployment"
            graph.package(folder, args.plain if ext == ".onnx" else args.probe, plan=plan)
            deploy = folder/"deploy.json"
            config = json.loads(deploy.read_bytes())
            config["direct_stream"] = dict(turns=16, cpu_placement="inherit")
            deploy.write_text(json.dumps(config))
            for mode in modes:
                runs[mode] = run(args.host, deploy, mode, cases, root)
        del graph
    return dict(identity=identity, files={k: digest(getattr(args, k)) for k in ("host", "plain", "probe", "trials")},
                runs=runs, medians=summarize(runs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "plain", "probe", "exports", "trials"):
        parser.add_argument(key, type=Path)
    print(json.dumps(measure(parser.parse_args())))
