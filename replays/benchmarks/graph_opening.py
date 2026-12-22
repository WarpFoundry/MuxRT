"""Replay BF16 opening policies with one experimental host and a trusted graph worker."""
import argparse
from collections import Counter
from contextlib import ExitStack
from itertools import permutations
import json
import os
from pathlib import Path
import shutil
from statistics import median
import tempfile

from builders.graph.batch import sha
from builders.graph.device import hardware
from builders.graph.ir import _inspect, _request
from builders.graph.widths import jobs, outputs, warm
from .graph_routes import opening_batches


def stage(source, worker, root, limit):
    package = root/"package"
    package.mkdir(parents=True)
    manifest = json.loads((source/"muxrt_model.json").read_bytes())
    target = manifest["targets"]["cuda"]
    graph = target["worker_options"]["graph"]
    if (manifest["files"] != ["weights.bin", "worker"] or graph.get("dtype") != "bf16"
            or graph.get("generation") != "greedy" or graph["prefix"]["fallback"] is not None
            or graph["nodes"][0]["shape"][0] < 273 or target["max_sessions"] != 1):
        raise ValueError("expected a single-session incremental BF16 graph")
    os.link(root.parent/"weights.bin", package/"weights.bin")
    shutil.copy2(worker, package/"worker")
    request = _request(graph, 4)
    info, = _inspect(package, worker, [request])
    request.pop("options")
    target.update(**request, execution_plan=info["execution_plan"], state_spec=info["state_spec"],
                  session_mib={"$device": (info["workspace_bytes"] + 1048575)//1048576})
    target.pop("open_batch_work", None)
    if limit:
        target["open_batch_work"] = {"forward": dict(pointer="/token_ids", limit=limit, padded=False)}
    (package/"muxrt_model.json").write_text(json.dumps(manifest))
    deploy = root/"deploy.json"
    deploy.write_text(json.dumps(dict(models=[dict(path="package", device="gpu", prewarm=False)])))
    return deploy


def trace(rows, size, count):
    result = dict(output=outputs(rows, size, count))
    rows = sorted(rows, key=lambda row: int(row["id"]))
    batches = opening_batches(rows, 4)
    result["groups"] = sorted(batches, key=lambda group: rows[group[0]]["trace"][0]["turn"])
    for row in rows:
        steps = row["trace"]
        if [s["phase"] for s in steps] != ["prefill"] + ["decode"]*(count-1):
            raise ValueError("unexpected generation phases")
    result["wait_ms"] = [r["first_dispatch_ms"] for r in rows]
    result["prefill_done_ms"] = [r["first_dispatch_ms"] +
        (r["trace"][0]["finish_us"]-r["trace"][0]["dispatch_us"])/1000 for r in rows]
    result["decode_step_ms"] = [(r["trace"][-1]["finish_us"]-r["trace"][0]["finish_us"])
                                / (1000*(count-1)) for r in rows]
    return result


def replay(host, source, worker, root, reverse=False):
    shutil.copyfile(source/"weights.bin", root/"weights.bin")
    deployments = [stage(source, worker, root/name, limit) for name, limit in (("full", 0), ("limited", 256))]
    modes = ("full", "prefix", "fill")
    startup = list(reversed(modes)) if reverse else list(modes)
    report = dict(startup=startup, host=sha(host), worker=sha(worker), weights=sha(root/"weights.bin"),
                  source=sha(source/"muxrt_model.json"), hardware=hardware(host), generated=17,
                  limit=256, modes=modes, trials=[])
    with ExitStack() as stack:
        hosts = {}
        for mode in startup:
            env = dict(os.environ, MUXRT_POLICY="round-robin", MUXRT_REPLAY_OPENING=mode)
            hosts[mode] = stack.enter_context(warm([host, "run", deployments[int(mode != "full")]],
                                                   env, lambda rows, size, count: rows))
        for lengths in ([128], [128, 192], [128, 192, 64, 64], [32, 256, 96, 128], [64]*4):
            timed, diagnostic = [jobs(lengths, 17, flag) for flag in (False, True)]
            size = len(lengths)
            for run in hosts.values():
                for _ in range(2):
                    rows, _ = run(timed, size, 17)
                    outputs(rows, size, 17)
            samples = {mode: [] for mode in modes}
            orders = list(permutations(modes))*2
            for order in orders:
                for mode in order:
                    rows, elapsed = hosts[mode](timed, size, 17)
                    samples[mode].append(dict(burst_ms=elapsed, output=outputs(rows, size, 17)))
            for i, order in enumerate(orders):
                for mode in order:
                    rows, _ = hosts[mode](diagnostic, size, 17)
                    samples[mode][i]["trace"] = trace(rows, size, 17)
            summary = {}
            for mode, records in samples.items():
                ms = median(r["burst_ms"] for r in records)
                details = [r["trace"] for r in records]
                summary[mode] = dict(burst_ms=ms, generated_per_s=size*17000/ms,
                    groups=Counter(str(d["groups"]) for d in details),
                    **{key: [median(d[key][i] for d in details) for i in range(size)]
                       for key in ("wait_ms", "prefill_done_ms", "decode_step_ms")})
            hashes = {h for records in samples.values() for r in records for h in (r["output"], r["trace"]["output"])}
            report["trials"].append(dict(lengths=lengths, orders=orders, outputs_match=len(hashes)==1,
                                         summary=summary, samples=samples))
    if not any([0, 2, 3] in r["trace"]["groups"] for t in report["trials"]
               if t["lengths"] in ([128, 192, 64, 64], [32, 256, 96, 128])
               for r in t["samples"]["fill"]):
        raise ValueError("opening replay did not change any batches")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "source", "worker"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reverse", action="store_true", help="reverse host startup order")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        print(json.dumps(replay(args.host.resolve(), args.source, args.worker.resolve(), Path(folder), args.reverse)))
