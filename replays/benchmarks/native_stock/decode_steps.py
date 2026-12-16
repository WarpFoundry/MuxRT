"""Compare bounded final-only decode turns against single steps on the same service."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile
from threading import Timer
from time import perf_counter_ns, sleep

from live_kv import digest


def prompt(pair, slot):
    return [11 + slot, 23 + pair] + [2, 3, 4, 5] * 15 + [7, 8]


def trial(proc, model, width, pair, cap, trace):
    jobs = []
    for i in range(width):
        data = dict(input_ids=prompt(pair, i), max_new_tokens=65)
        if cap != 1:
            data["decode_steps"] = cap
        jobs.append(dict(id=f"{width}-{pair}-{cap}-{int(trace)}-{i}", model=model,
                         task="generate", input=data, trace=trace))
    line = json.dumps(jobs, separators=(",", ":")) + "\n"
    start = perf_counter_ns()
    proc.stdin.write(line)
    proc.stdin.flush()
    lines = [proc.stdout.readline() for _ in jobs]
    client_us = (perf_counter_ns() - start) / 1000
    rows = sorted(map(json.loads, lines), key=lambda r: r["id"])
    for req, r in zip(jobs, rows, strict=True):
        if req["id"] != r["id"] or "error" in r:
            raise ValueError(str(r)[:300])
    return dict(pair=pair, cap=cap, width=width, traced=trace, client_us=client_us,
                tokens=[r["ok"]["token_ids"] for r in rows],
                traces=[r.get("trace", []) for r in rows] if trace else [])


def handoff(proc, model, foreground):
    runs = []
    for pair in range(4):
        def send(front):
            jobs = []
            for i in range(2):
                job = dict(id=f"{pair}-{int(front)}-{i}", model=foreground if front else model,
                           task="generate", trace=True, priority=8 if front else 0,
                           input=dict(input_ids=prompt(1, i), max_new_tokens=2 if front else 65,
                                      decode_steps=1 if front or pair == 0 else 8))
                if front:
                    job["deadline_ms"] = 2000
                jobs.append(job)
            print(json.dumps(jobs), file=proc.stdin, flush=True)

        send(False)
        rows = []
        if pair == 0:
            rows = [json.loads(proc.stdout.readline()) for _ in range(2)]
        else:
            sleep(.041 + pair * .007)
        send(True)
        while len(rows) < 4:
            rows.append(json.loads(proc.stdout.readline()))
        runs.append(sorted(rows, key=lambda r: r["id"]))
    return runs


def verify_handoff(data):
    if len(data["models"]) != 2:
        raise ValueError("missing model")
    for model, entry in data["models"].items():
        foreground = model
        if data.get("cross"):
            foreground, = set(data["models"]) - {model}
        runs = entry["samples"]
        if len(runs) != 4:
            raise ValueError("expected control and three interruptions")
        device = runs[0][0]["trace"][0]["compute"]
        if len(device) != 1:
            raise ValueError("expected a single compute queue")
        for pair, rows in enumerate(runs):
            if len(rows) != 4:
                raise ValueError("missing session")
            for i, r in enumerate(rows):
                if (r["id"] != f"{pair}-{i // 2}-{i % 2}" or r["ok"] != runs[0][i]["ok"]
                        or len(r["ok"]["token_ids"]) != (2 if i >= 2 else 65)):
                    raise ValueError("wrong session or changed output")
                expected = model if i < 2 else foreground
                if r["plan"] != runs[0][i]["plan"] or r["plan"].split("@")[0] != expected:
                    raise ValueError("wrong execution plan")
                count = 0
                for step in r["trace"]:
                    if (step["compute"] != device or step["plan"] != r["plan"]
                            or step["batch_width"] != 2):
                        raise ValueError("changed device, plan or batch")
                    count += step["tokens"]
                    if (step["resources"]["cached_tokens"] != 63 + count
                            or step["tokens"] > (1 if not pair or i >= 2 else 8)):
                        raise ValueError("invalid cache or token accounting")
                if count != len(r["ok"]["token_ids"]):
                    raise ValueError("missing committed token")
            if not pair:
                continue
            signal, = [t for t in rows[0]["trace"] if "yield_requested_us" in t]
            if (signal["phase"] not in ("decode", "decode_layers") or signal["tokens"] >= 8
                    or not all(r["trace"][0]["turn"] == signal["turn"] + 1 for r in rows[2:])
                    or max(r["trace"][-1]["turn"] for r in rows[2:]) >=
                       min(r["trace"][-1]["turn"] for r in rows[:2])):
                raise ValueError("no early handoff")
            for r in rows[:2]:
                trace = r["trace"]
                index, = [i for i, t in enumerate(trace) if "yield_requested_us" in t]
                step = trace[index]
                if (step["turn"] != signal["turn"]
                        or not step["dispatch_us"] <= step["yield_requested_us"] <= step["finish_us"]
                        or index + 1 == len(trace)
                        or trace[index + 1]["turn"] != 1 + max(f["trace"][-1]["turn"] for f in rows[2:])):
                    raise ValueError("missing batch handoff or immediate resumption")
            print(model, "->", foreground, pair, signal["phase"], signal["tokens"], "committed, first dispatch ms",
                  round(max(r["first_dispatch_ms"] for r in rows[2:]), 3))


def collect(host, worker, catalog, pressure, cross):
    config = json.loads(catalog.read_text())
    config["prewarm"] = []
    results = dict(host=digest(host), models={}, pressure=pressure)
    plans = config["plans"]
    if cross:
        if len(plans) != 2 or len({p["model"] for p in plans}) != 2:
            raise ValueError("need two distinct models")
        results["cross"] = True
    for plan in plans:
        plan["release"]["worker"].update(source=str(worker), sha256=digest(worker))
    for index, plan in enumerate(plans):
        config["plans"] = plans if cross else [plan]
        foreground = plans[1 - index if cross else index]["model"]
        model = plan["model"]
        files = {k: v["sha256"] for k, v in plan["release"].items()}
        samples = []
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "catalog.json"
            path.write_text(json.dumps(config))
            with subprocess.Popen([host, "run", path], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True) as proc:
                watchdog = Timer(150, proc.kill)
                watchdog.start()
                try:
                    if pressure:
                        samples = handoff(proc, model, foreground)
                    else:
                        for width in (1, 4):
                            for cap in (1, 4):
                                trial(proc, model, width, 0, cap, False)
                            for pair in range(1, 7):
                                order = (1, 4) if pair % 2 else (4, 1)
                                for trace in (True, False):
                                    for cap in order:
                                        samples.append(trial(proc, model, width, pair, cap, trace))
                            print(model, width, "complete", flush=True)
                    proc.stdin.close()
                    if proc.wait(timeout=15):
                        raise RuntimeError("service failed")
                finally:
                    watchdog.cancel()
                    if proc.poll() is None:
                        proc.kill()
        results["models"][model] = dict(files=files, samples=samples)
    return results


def check_trace(sample):
    cap, width = sample["cap"], sample["width"]
    traces = sample["traces"]
    if len(traces) != width:
        raise ValueError("missing trace")
    turns = [r["turn"] for r in traces[0]]
    for trace in traces:
        if len(trace) != 1 + 64 // cap or turns != [r["turn"] for r in trace]:
            raise ValueError("split or incomplete batch")
        for i, r in enumerate(trace):
            if (r["phase"] != ("decode" if i else "prefill")
                    or r["tokens"] != (cap if i else 1)
                    or r["work"] != dict(unit="tokens", count=cap if i else 64)
                    or r["resources"]["cached_tokens"] != 64 + i * cap
                    or r["batch_width"] != width or r["finish_us"] <= r["dispatch_us"]):
                raise ValueError("invalid phase, committed work or batch width")
    elapsed = max(t[-1]["finish_us"] for t in traces) - max(t[0]["finish_us"] for t in traces)
    return elapsed, max(r["ms"] for t in traces for r in t[1:])


def verify(data):
    models = data["models"]
    if len(models) != 2 or len({m["files"]["worker"] for m in models.values()}) != 1:
        raise ValueError("expected two checkpoints on one worker")
    for name, model in models.items():
        rows = model["samples"]
        schedule = [(w, p, traced, cap) for w in (1, 4) for p in range(1, 7)
                    for traced in (True, False) for cap in ((1, 4) if p % 2 else (4, 1))]
        refs, groups = {}, {}
        for expected, s in zip(schedule, rows, strict=True):
            w, pair, traced, cap = key = s["width"], s["pair"], s["traced"], s["cap"]
            if key != expected or not s["client_us"] > 0:
                raise ValueError("unexpected order or timing")
            tokens = s["tokens"]
            if (len(tokens) != w or any(len(t) != 65 for t in tokens)
                    or tokens != refs.setdefault((w, pair), tokens)):
                raise ValueError("changed or truncated output")
            groups[key] = check_trace(s) if traced else (s["client_us"], 0)
        for width in (1, 4):
            for traced in (True, False):
                times = {c: [groups[width, p, traced, c][0] for p in range(1, 7)] for c in (1, 4)}
                a, b = times[1], times[4]
                gains = [100 * (x / y - 1) for x, y in zip(a, b)]
                print(name, width, "decode" if traced else "client", "median ms",
                      round(median(a) / 1000, 3), round(median(b) / 1000, 3),
                      "paired throughput % median/min/max",
                      *(round(v, 2) for v in (median(gains), min(gains), max(gains))))
                if traced:
                    print("max decode turn ms", *(round(max(groups[width, p, True, c][1]
                                                               for p in range(1, 7)), 3) for c in (1, 4)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", type=Path, nargs=3, metavar=("HOST", "WORKER", "CATALOG"))
    parser.add_argument("--handoff", action="store_true", help="capture high-priority interruptions")
    parser.add_argument("--cross", action="store_true", help="interrupt with the other model")
    args = parser.parse_args()
    if args.run:
        data = collect(*(p.resolve() for p in args.run),
                       pressure=args.handoff or args.cross, cross=args.cross)
        args.output.write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))
    panel = json.loads(gzip.decompress(args.output.read_bytes()))
    if args.cross and not (panel.get("pressure") and panel.get("cross")):
        raise ValueError("missing cross-model handoff")
    if panel.get("pressure"):
        verify_handoff(panel)
    else:
        verify(panel)
