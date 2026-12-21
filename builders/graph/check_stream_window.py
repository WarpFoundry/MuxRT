"""Check grouped direct streams across page boundaries and invalid predictions."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import torch

from .ir import Graph


def package(root, workers, optimizer, poison=None):
    root.mkdir()
    graph = Graph()
    eye = torch.eye(64, dtype=torch.bfloat16)
    table = eye.roll(1, dims=1)
    if poison is not None:
        table[poison] = float("nan")

    def weight(name, value):
        return graph.weight(name, [64, 64], value.view(torch.uint16).numpy().tobytes())

    x = graph.embedding("ids", weight("embedding", table), 128)
    graph.emit("scores", "linear", [x, weight("head", eye)])
    base, path = root/"base", root/"plan.json"
    graph.package(base, workers[0])
    subprocess.run([sys.executable, "-I", optimizer, base, path, "--greedy"], check=True, stdout=subprocess.DEVNULL)
    plan = json.loads(path.read_bytes())
    for i, worker in enumerate(workers):
        graph.package(root/str(i), worker, plan=plan)
    return [root/str(i)/"deploy.json" for i in range(len(workers))]


def job(index, count, more=False):
    return dict(id=str(index), model="graph", task="forward",
                input=dict(token_ids=[0], max_new_tokens=count, more_generation=more))


def check(root, host, workers, optimizer):
    deployments = package(root/"valid", workers, optimizer)
    samples = []
    for index in (0, 1, 1, 0):
        cmd = [host, "stream", deployments[index], "--reuse", "--turns", "16"]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
            def exchange(row, expected):
                proc.stdin.write(json.dumps(row)+"\n")
                proc.stdin.flush()
                reply = json.loads(proc.stdout.readline())
                if reply != expected:
                    raise ValueError((reply, expected))
            ids = [(i+1)%64 for i in range(96)]
            exchange(job("a", 14, True), dict(partial=dict(position=14, token_ids=ids[:14])))
            exchange(dict(sequence=0, end=False, data=dict(max_new_tokens=19)),
                     dict(partial=dict(position=33, token_ids=ids[:33])))
            exchange(dict(sequence=1, end=True, data=dict(max_new_tokens=63)), dict(ok=dict(token_ids=ids)))
            warm = perf_counter_ns()
            while perf_counter_ns()-warm < 200_000_000:
                exchange(job("warm", 96), dict(ok=dict(token_ids=ids)))
            times = []
            for i in range(128):
                start = perf_counter_ns()
                exchange(job(i, 96), dict(ok=dict(token_ids=ids)))
                times.append(perf_counter_ns()-start)
            samples.append(dict(worker=index, latency_ns=times))
            proc.stdin.close()
            if proc.wait(timeout=30):
                raise RuntimeError("stream failed")
    errors = []
    for position in (1, 8, 16, 17, 18):
        deploy, = package(root/f"bad-{position}", workers[:1], optimizer, position)
        for turns in (1, 16):
            for count in (position+1, 45):
                result = subprocess.run([host, "stream", deploy, "--reuse", "--turns", str(turns)],
                                        input=json.dumps(job("bad", count))+"\n", text=True,
                                        capture_output=True, timeout=30)
                if not result.returncode or result.stdout or "nonfinite generation logits" not in result.stderr:
                    raise ValueError((position, turns, count, result.stdout, result.stderr))
                errors.append(dict(position=position, turns=turns, count=count))
    return dict(samples=samples, rejected=errors)


if __name__ == "__main__":
    host, current, previous, optimizer = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(check(Path(tmp), host, [current, previous], optimizer)))
