"""Compare two workers on the same iterative deployment and stream window."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
from statistics import median
import tempfile
from time import perf_counter_ns

from builders.graph.batch import digest, sha
from builders.graph.device import hardware
from builders.graph.wire import channel, receive


def compare(host, folder, previous, examples, turns, repeats):
    if not examples or repeats < 7 or not 2 <= turns <= 16:
        raise ValueError("expected matrix examples, at least seven repeats and a grouped stream")
    packets = [(json.dumps(dict(id=str(i), model="graph", task="forward", input=x),
                           allow_nan=False)+"\n").encode() for i, x in enumerate(examples)]
    if max(row["iterations"] for row in examples) <= turns:
        raise ValueError("include a request spanning multiple windows")
    expected = None
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package = folder/"package"
        worker = package/"worker"
        sources = {"before": previous, "after": worker}
        shutil.copy2(folder/"deploy.json", root)
        shutil.copytree(package, root/"package", ignore=shutil.ignore_patterns("worker"))
        shutil.copy2(previous, root/"package/worker")
        deployments = {"before": root, "after": folder}
        hashes = {name: sha(path) for name, path in sources.items()}
        if hashes["before"] == hashes["after"]:
            raise ValueError("identical worker binaries")
        for order in (list(sources), list(reversed(sources))):
            samples = {name: [[] for _ in packets] for name in order}
            with ExitStack() as stack:
                peers = {}
                for name in order:
                    dest = deployments[name]
                    if sha(dest/"package/worker") != hashes[name]:
                        raise ValueError("worker changed")
                    command = [host, "stream", dest/"deploy.json", "--reuse", "--turns", str(turns)]
                    env = dict(os.environ, MUXRT_CACHE=str(root/("cache-"+name)))
                    peers[name] = stack.enter_context(channel(command, env=env))
                trial = 0
                ready = None
                while len(samples["before"][0]) < repeats:
                    for name in order if trial % 2 == 0 else reversed(order):
                        proc = peers[name]
                        outputs = []
                        for packet, series in zip(packets, samples[name], strict=True):
                            start = perf_counter_ns()
                            proc.stdin.write(packet)
                            proc.stdin.flush()
                            reply, end = receive(proc)
                            outputs.append(reply["ok"])
                            if ready == 0:
                                series.append(end-start)
                        if expected is None:
                            expected = outputs
                        if outputs != expected:
                            raise ValueError("iteration output changed")
                    trial += 1
                    if ready is None:
                        ready = perf_counter_ns()+150_000_000
                    elif ready > 0 and perf_counter_ns() >= ready:
                        ready = 0
            runs.extend(dict(worker=name, latency_ns=samples[name]) for name in order)
        ratios = [[median(a)/median(b) for a, b in zip(old["latency_ns"], new["latency_ns"], strict=True)]
                  for old, new in ((runs[0], runs[1]), (runs[3], runs[2]))]
        return dict(host_sha256=sha(host), hardware=hardware(host), workers=hashes, turns=turns,
                    affinity=sorted(os.sched_getaffinity(0)), deployment_sha256=sha(folder/"deploy.json"),
                    files={p.name: sha(p) for p in package.iterdir() if p != worker},
                    inputs_sha256=digest(examples), outputs_sha256=digest(expected),
                    iterations=[row["iterations"] for row in examples], speedups=ratios, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "folder", "previous", "examples"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--turns", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=64)
    args = parser.parse_args()
    print(json.dumps(compare(args.host, args.folder, args.previous, json.loads(args.examples.read_bytes()),
                             args.turns, args.repeats), indent=2))
