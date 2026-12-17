"""Measure four simultaneous one-token requests with separate and combined opens."""
import argparse
from copy import deepcopy
import gzip
import json
import os
from math import isfinite
from pathlib import Path
from statistics import median
import subprocess
import tempfile
from threading import Timer
from time import perf_counter_ns

from live_kv import digest

LENGTHS = (16, 64, 128)
ORDER = ("separate", "combined", "combined", "separate")


def burst(proc, model, index, size, deadline_ms=None, width=4):
    requests = [
        dict(id=f"{index}-{size}-{i}", model=model, task="generate", trace=True,
             input=dict(input_ids=[11 + i] + [2, 3, 4, 5] * (size // 4 - 1) + [6, 7, 8],
                        max_new_tokens=1))
        for i in range(width)
    ]
    if deadline_ms is not None:
        for job in requests:
            job["deadline_ms"] = deadline_ms
    line = json.dumps(requests, separators=(",", ":")) + "\n"
    start = perf_counter_ns()
    proc.stdin.write(line)
    proc.stdin.flush()
    replies = [proc.stdout.readline() for _ in requests]
    elapsed = (perf_counter_ns() - start) / 1000
    rows = sorted(map(json.loads, replies), key=lambda r: r["id"])
    tokens = []
    for req, r in zip(requests, rows, strict=True):
        if "error" in r:
            raise ValueError(r["error"])
        step, = r["trace"]
        if req["id"] != r["id"] or step["batch_width"] != width:
            raise ValueError("request split or reordered")
        token, = r["ok"]["token_ids"]
        tokens.append(token)
    return dict(size=size, client_us=elapsed, step_ms=step["ms"], tokens=tokens,
                window_ms=step["batch_window_ms"])


def sample(host, config, audit=False, deadline_ms=None):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        path = root / "catalog.json"
        path.write_text(json.dumps(config))
        env = dict(os.environ)
        env.pop("MUXRT_LOG_DIR", None)
        env.pop("EDGE_LOG_DIR", None)
        if audit:
            env.update(MUXRT_LOG_DIR=str(root / "logs"), MUXRT_LOG_LEVEL="info")
        allowed = os.sched_getaffinity(0)
        with subprocess.Popen([host, "run", path], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True, env=env) as proc:
            model = config["plans"][0]["model"]
            timer = Timer(90, proc.kill)
            timer.start()
            try:
                # Bind only the measuring process, after the child inherited the service mask.
                if "BENCH_CLIENT_CPU" in env:
                    os.sched_setaffinity(0, {int(env["BENCH_CLIENT_CPU"])})
                samples = []
                # With no static step cost, deadline admission needs a warm measurement.
                if deadline_ms is not None:
                    burst(proc, model, -1, 16)
                    for size in LENGTHS:
                        burst(proc, model, -2, size, width=1)
                for i in range(1 if audit else 41):
                    for size in ((16,) if audit else LENGTHS[::(-1 if i % 2 else 1)]):
                        row = burst(proc, model, i, size, deadline_ms)
                        if i:
                            samples.append(row)
                proc.stdin.close()
                if proc.wait(timeout=15):
                    raise RuntimeError("unexpected exit")
            finally:
                os.sched_setaffinity(0, allowed)
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()
        if not audit:
            return samples
        events = [json.loads(line) for f in (root / "logs").glob("*") if f.is_file()
                  for line in f.read_text().splitlines() if line]
        commands = [e["fields"]["op"] for e in events
                    if e["event"] == "worker_command"
                    and e["fields"]["op"] in ("open", "tick_batch", "open_tick_batch")]
        if deadline_ms is not None:
            if commands[:1] != ["open_tick_batch"]:
                raise ValueError("expected untimed opening batch")
            return commands[1:]
        return commands


def collect(old, new, worker, catalog, deadline_ms=None):
    hosts = dict(separate=old, combined=new)
    panel = dict(client_cpu=os.getenv("BENCH_CLIENT_CPU"), hosts={k: digest(path) for k, path in hosts.items()}, models={})
    panel["deadline_ms"] = deadline_ms
    original = json.loads(catalog.read_text())
    for plan in original["plans"]:
        config = deepcopy(original)
        config.update(plans=[plan], prewarm=[])
        plan["release"]["worker"].update(source=str(worker), sha256=digest(worker))
        files = {name: f["sha256"] for name, f in plan["release"].items()}
        audit = {k: sample(path, config, True, deadline_ms) for k, path in hosts.items()}
        print(plan["model"], audit, flush=True)
        runs = [sample(hosts[key], config, deadline_ms=deadline_ms) for key in ORDER]
        panel["models"][plan["model"]] = dict(files=files, audit=audit, runs=runs)
    return panel


def verify(panel):
    if len(set(panel["hosts"].values())) != 2 or len(panel["models"]) != 2:
        raise ValueError("expected two hosts and two models")
    if len({m["files"]["worker"] for m in panel["models"].values()}) != 1:
        raise ValueError("worker changed")
    for model, data in panel["models"].items():
        if data["audit"] != dict(separate=["open"] * 4 + ["tick_batch"], combined=["open_tick_batch"]):
            raise ValueError("unexpected command sequence")
        controls = {}
        for _, rows in zip(ORDER, data["runs"], strict=True):
            if len(rows) != 120:
                raise ValueError("missing burst")
            for r in rows:
                if panel.get("deadline_ms") is not None and not 0 < r["window_ms"] <= panel["deadline_ms"]:
                    raise ValueError("missing deadline window")
                if not all(isfinite(r[k]) and r[k] > 0 for k in ("client_us", "step_ms")):
                    raise ValueError("invalid measurement")
                if len(r["tokens"]) != 4 or controls.setdefault(r["size"], r["tokens"]) != r["tokens"]:
                    raise ValueError("changed output")
        for size in LENGTHS:
            values = [[r["client_us"] for r in run if r["size"] == size] for run in data["runs"]]
            if any(len(v) != 40 for v in values):
                raise ValueError("unbalanced measurement")
            a, b = median(values[0] + values[3]), median(values[1] + values[2])
            steps = [[r["step_ms"] * 1000 for r in run if r["size"] == size] for run in data["runs"]]
            saved = median(steps[0] + steps[3]) - median(steps[1] + steps[2])
            print(model, size, "separate/combined us", round(a, 1), round(b, 1),
                  "latency change %", round((b / a - 1) * 100, 2), "step us saved", round(saved, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", type=Path, nargs=4, metavar=("OLD", "NEW", "WORKER", "CATALOG"))
    parser.add_argument("--deadline-ms", type=int, help="set an end-to-end deadline for every request")
    args = parser.parse_args()
    if args.deadline_ms is not None and args.deadline_ms <= 0:
        parser.error("deadline must be positive")
    if args.run:
        panel = collect(*(p.resolve() for p in args.run), deadline_ms=args.deadline_ms)
        args.output.write_bytes(gzip.compress(json.dumps(panel).encode(), mtime=0))
    panel = json.loads(gzip.decompress(args.output.read_bytes()))
    if args.deadline_ms is not None and panel.get("deadline_ms") != args.deadline_ms:
        raise ValueError("different deadline")
    verify(panel)
