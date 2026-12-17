"""Open-loop streamed arrivals during saturated, final-only decode on a second instance."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from math import ceil, isfinite
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Timer
from time import perf_counter_ns, sleep

from client_burst import memory_samples
from decode_steps import prompt
from live_kv import digest


def graph_mode():
    mode = os.environ.get("MUXRT_CUDA_GRAPH_SEGMENTS")
    return mode if mode in ("4", "auto") else None


def schedule(models, interval, cap, duration, trace):
    events = []
    for front, model in enumerate(models):
        for i, ms in enumerate(range(37 if front else 0, duration, 80 if front else interval)):
            jobs = []
            for slot in range(1 if front else 4):
                data = dict(input_ids=prompt(i, slot), max_new_tokens=3 if front else 65)
                job = dict(id=f"{front}-{i}-{slot}", model=model, task="generate",
                           priority=8 if front else 0, input=data, trace=trace)
                if front:
                    data["stream"] = True
                    job["deadline_ms"] = 50
                elif cap != 1:
                    data["decode_steps"] = cap
                jobs.append(job)
            events.append((ms, jobs))
    return sorted(events, key=lambda e: e[0])


def run(proc, events):
    packets = [(ms, json.dumps(jobs).encode() + b"\n") for ms, jobs in events]
    results = {j["id"]: dict(tokens=[], us=[]) for _, jobs in events for j in jobs}
    pending = set(results)

    def submit():
        times = []
        for ms, packet in packets:
            sleep(max(0, (start + ms * 1000000 - perf_counter_ns()) / 1e9))
            times.append((perf_counter_ns() - start) // 1000)
            proc.stdin.write(packet)
            proc.stdin.flush()
        return times

    measure = os.environ.get("MUXRT_MEASURE_WORKER_STEPS") == "1"

    def decode(now, line):
        frame = json.loads(line)
        key = frame["id"]
        if key not in pending or "error" in frame:
            raise ValueError(str(frame)[:400])
        row = results[key]
        row["us"].append(now)
        if "delta" in frame:
            delta = frame["delta"]
            if delta["index"] != len(row["tokens"]):
                raise ValueError("out of order")
            row["tokens"].append(delta["token_id"])
            return
        pending.remove(key)
        ids = frame["ok"]["token_ids"]
        if row["tokens"] != ids[:-1] and key.startswith("1-"):
            raise ValueError("stream mismatch")
        if "trace" in frame:
            row["turn_ms"] = [t["ms"] for t in frame["trace"]]
            waits = [i for i, t in enumerate(frame["trace"]) if t["phase"] == "cache_wait"]
            if waits:
                row["waits"] = waits
            checkpoints = [[i, t["resources"]["completed_layers"]]
                           for i, t in enumerate(frame["trace"]) if t["phase"] == "decode_layers"]
            if checkpoints:
                row["decode_layers"] = checkpoints
            if measure:
                row["turns"] = [t["turn"] for t in frame["trace"]]
                row["phases"] = [t["phase"] for t in frame["trace"]]
                row["timings"] = {str(t["turn"]): t["resources"]["generation_timing"]
                                  for t in frame["trace"] if "generation_timing" in t["resources"]}
        row.update(tokens=ids, dispatch_ms=frame["first_dispatch_ms"], plan=frame["plan"],
                   commits=[[t["tokens"], None if t["phase"] == "cache_wait"
                             else t["resources"]["cached_tokens"]]
                            for t in frame.get("trace", [])])

    # The fixed-length workload has a known frame count. Decode large timing
    # payloads after delivery so JSON parsing cannot stall the sender thread.
    frames = sum(j["input"]["max_new_tokens"] if j["input"].get("stream") else 1
                 for _, jobs in events for j in jobs)
    received = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        start = perf_counter_ns()
        sender = pool.submit(submit)
        for _ in range(frames):
            line = proc.stdout.readline()
            now = (perf_counter_ns() - start) // 1000
            if not measure:
                decode(now, line)
                continue
            if not line or (b'"error"' in line and "error" in json.loads(line)):
                raise ValueError(f"missing or failed delivery: {line[:400]!r}")
            received.append((now, line))
        sent = sender.result()
    for now, line in received:
        decode(now, line)
    if pending:
        raise ValueError("missing terminal response")
    return dict(sent=sent, rows=results)


def crossover(slice_ms):
    candidate = "auto" if slice_ms else 4
    return (1, candidate, candidate, 1)


def collect(host, worker, catalog, directory, duration, trace, slice_ms, previous=None):
    config = json.loads(catalog.read_text())
    if slice_ms:
        config["step_slice_ms"] = slice_ms
    elif "step_slice_ms" in config:
        raise ValueError("fixed step runs require an unsliced catalog")
    models = [p["model"] for p in config["plans"]]
    if len(set(models)) != 2 or len(models) != 2:
        raise ValueError("two distinct plans required")
    for plan in config["plans"]:
        plan["release"]["worker"].update(source=str(worker), sha256=digest(worker))
    budget, = [v for k, v in config["devices"].items() if k.startswith("cuda:")]
    path = directory / "catalog.json"
    path.write_text(json.dumps(config))
    result = dict(host=digest(host), worker=digest(worker), models=models, duration=duration, trace=trace,
                  releases=[{k: v["sha256"] for k, v in p["release"].items()} for p in config["plans"]],
                  runs=[])
    mode = graph_mode()
    if mode:
        result["graph_segments"] = mode
    if trace and mode:
        result["checkpoint_depths"] = {
            p["model"]: json.loads(Path(p["release"]["config.json"]["source"]).read_text())["num_hidden_layers"]
            for p in config["plans"]}
    if slice_ms:
        result["slice_ms"] = slice_ms
    if previous:
        result["previous_worker"] = digest(previous)
        if not slice_ms or result["previous_worker"] == result["worker"]:
            raise ValueError("need a distinct control worker and automatic slice")
    for direction, interval in enumerate((240, 560)):
        order = models if not direction else models[::-1]
        for index, cap in enumerate(crossover(slice_ms)):
            sample = dict(direction=direction, interval=interval, cap=cap)
            if previous:
                cap = "auto"
                control = index in (0, 3)
                source = previous if control else worker
                sha = result["previous_worker"] if control else result["worker"]
                for plan in config["plans"]:
                    plan["release"]["worker"].update(source=str(source), sha256=sha)
                path.write_text(json.dumps(config))
                sample.update(cap=cap, worker=sha, variant="previous" if control else "candidate")
            with subprocess.Popen([host, "run", path], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, start_new_session=True) as proc:
                timer = Timer(120, proc.kill)
                timer.start()
                try:
                    for model in order:
                        warmup(proc, model)
                    with memory_samples(proc, sample, budget):
                        sample.update(run(proc, schedule(order, interval, cap, duration, trace)))
                    proc.stdin.close()
                    if proc.wait(timeout=15):
                        raise RuntimeError("service failed")
                finally:
                    timer.cancel()
                    if proc.poll() is None:
                        proc.kill()
            result["runs"].append(sample)
            print(direction, sample.get("variant", cap), sample["gpu_memory"], flush=True)
    return result


def warmup(proc, model):
    jobs = [dict(id=f"warm-{model}-{i}", model=model, task="generate",
                 input=dict(input_ids=prompt(0, i), max_new_tokens=8)) for i in range(4)]
    proc.stdin.write(json.dumps(jobs).encode() + b"\n")
    proc.stdin.flush()
    for _ in jobs:
        if "ok" not in json.loads(proc.stdout.readline()):
            raise ValueError("warmup failed")


def tails(values):
    ordered = sorted(values)
    return "/".join(f"{ordered[ceil(p * len(values)) - 1]:.3f}" for p in (.95, .99))


def verify(data):
    duration = data["duration"]
    trace = data["trace"]
    if "slice_ms" in data and (type(data["slice_ms"]) is not int or data["slice_ms"] <= 0):
        raise ValueError("invalid scheduler slice")
    if (duration < 8000 or len(data["models"]) != 2 or len(set(data["models"])) != 2
            or len(data["releases"]) != 2
            or any(r["worker"] != data["worker"] for r in data["releases"])):
        raise ValueError("expected two models on one worker and at least 100 arrivals")
    if "previous_worker" in data:
        if (not data.get("slice_ms") or data["worker"] == data["previous_worker"]
                or [(s["direction"], s["cap"], s["variant"], s["worker"]) for s in data["runs"]] != [
                    (d, "auto", variant, data["previous_worker" if variant == "previous" else "worker"])
                    for d in (0, 1) for variant in ("previous", "candidate", "candidate", "previous")]):
            raise ValueError("invalid worker comparison")
    elif [(s["direction"], s["cap"]) for s in data["runs"]] != [
            (d, c) for d in (0, 1) for c in crossover(data.get("slice_ms"))]:
        raise ValueError("missing crossover runs")
    reference = {}
    print("background cap dispatch_ms TTFT_ms gap_ms late done tokens drain_ms peak_MiB jitter_ms multi")
    for sample in data["runs"]:
        d, cap = sample["direction"], sample["cap"]
        models = data["models"][::-1] if d else data["models"]
        if sample["interval"] != (240, 560)[d]:
            raise ValueError("background schedule changed")
        events = schedule(models, sample["interval"], cap, duration, trace)
        rows = sample["rows"]
        if set(rows) != {j["id"] for _, jobs in events for j in jobs}:
            raise ValueError("request set changed")
        dispatch, first, gaps, jitter = [], [], [], []
        late = done = multi = 0
        widths, times = Counter(), []
        for (ms, jobs), sent in zip(events, sample["sent"], strict=True):
            jitter.append(sent / 1000 - ms)
            if not 0 <= jitter[-1] < 5:
                raise ValueError("arrival outside 5 ms replay tolerance")
            for job in jobs:
                key = job["id"]
                front = job["priority"] > 0
                row = rows[key]
                tokens, us = row["tokens"], row["us"]
                if (row["plan"].split("@")[0] != job["model"]
                        or len(tokens) != job["input"]["max_new_tokens"]
                        or len(us) != (len(tokens) if front else 1)
                        or us != sorted(us) or us[0] < sent
                        or reference.setdefault((d, key), tokens) != tokens):
                    raise ValueError(f"bad delivery or changed tokens {d} {cap} {key}")
                if bool(row["commits"]) != trace:
                    raise ValueError("missing or unexpected trace")
                limit = 1 if front else (8 if cap == "auto" else cap)
                if trace and "slice_ms" in data:
                    for (n, _), elapsed in zip(row["commits"], row["turn_ms"], strict=True):
                        if not isfinite(elapsed) or elapsed < 0:
                            raise ValueError("invalid turn duration")
                        if n > 1:
                            widths[n] += 1
                            times.append(elapsed)
                total = 0
                waits = row.get("waits", [])
                if len(set(waits)) != len(waits) or any(not 0 <= w < len(row["commits"]) for w in waits):
                    raise ValueError("invalid cache wait positions")
                for pos, (n, cached) in enumerate(row["commits"]):
                    if pos in waits:
                        if n != 0 or cached is not None:
                            raise ValueError("cache wait changed token state")
                        continue
                    total += n
                    multi += n > 1
                    if not 0 <= n <= limit or cached != (63 + total if total else 0):
                        raise ValueError(f"invalid KV commit {key}: {n} {cached} {total}")
                if trace and total != len(tokens):
                    raise ValueError("missing token")
                if front:
                    dispatch.append(row["dispatch_ms"])
                    first.append((us[0] - sent) / 1000)
                    gaps.extend((b - a) / 1000 for a, b in zip(us, us[1:]))
                    late += us[-1] - sent > job["deadline_ms"] * 1000
                else:
                    done += us[-1] <= duration * 1000
        if trace and cap != 1 and not multi:
            raise ValueError("multi-step path was never exercised")
        mem = sample["gpu_memory"]
        if (mem["budget_mib"] != data["runs"][0]["gpu_memory"]["budget_mib"]
                or not mem["active_samples"] or not 0 < mem["peak_bytes"] <= mem["budget_mib"] * 2**20):
            raise ValueError("missing memory samples or budget exceeded")
        drain = max(0, max(r["us"][-1] for r in rows.values()) / 1000 - duration)
        print(models[0], sample.get("variant", cap), tails(dispatch), tails(first), tails(gaps), late, done,
              done * 65, round(drain, 2), mem["peak_bytes"] / 2**20, round(max(jitter), 3), multi if trace else "-")

        waits = sum(len(row.get("waits", [])) for row in rows.values())
        if waits:
            print("cache wait receipts", waits)
        if times:
            print("multi-step receipts", dict(sorted(widths.items())), "P95/P99 ms", tails(times),
                  "over slice", sum(t > data["slice_ms"] for t in times))

    return reference


def compare(service, traced):
    if service["trace"] or not traced["trace"]:
        raise ValueError("expected timing then traced runs")
    if service.get("graph_segments") != traced.get("graph_segments"):
        raise ValueError("different graph checkpoint policies")
    if service.get("previous_worker") != traced.get("previous_worker"):
        raise ValueError("different control workers")
    if service.get("slice_ms") != traced.get("slice_ms"):
        raise ValueError("different step budgets")
    for field in ("host", "worker", "releases", "models", "duration"):
        if service[field] != traced[field]:
            raise ValueError(f"changed {field}")
    if service["runs"][0]["gpu_memory"]["budget_mib"] != traced["runs"][0]["gpu_memory"]["budget_mib"]:
        raise ValueError("changed memory budget")
    if verify(service) != verify(traced):
        raise ValueError("tracing changed generated tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", type=Path, nargs=3)
    parser.add_argument("--duration", type=int, default=8000)
    parser.add_argument("--trace", action="store_true", help="capture full KV commits")
    parser.add_argument("--compare-trace", type=Path, help="also verify the matching traced archive")
    parser.add_argument("--auto-slice-ms", type=int, help="compare auto against single steps under this grant")
    parser.add_argument("--previous-worker", type=Path, help="compare two workers in automatic mode")
    args = parser.parse_args()
    if args.auto_slice_ms is not None and args.auto_slice_ms <= 0:
        parser.error("slice must be positive")
    if args.run:
        if args.duration < 8000:
            parser.error("duration must be at least 8000 ms")
        with TemporaryDirectory() as tmp:
            data = collect(*(p.resolve() for p in args.run), Path(tmp), args.duration, args.trace,
                           args.auto_slice_ms, args.previous_worker.resolve() if args.previous_worker else None)
            args.output.write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))
    panel = json.loads(gzip.decompress(args.output.read_bytes()))
    if args.auto_slice_ms is not None and panel.get("slice_ms") != args.auto_slice_ms:
        parser.error("archive does not match requested slice")
    if args.previous_worker and panel.get("previous_worker") != digest(args.previous_worker):
        parser.error("archive does not match requested control worker")
    if args.compare_trace:
        compare(panel, json.loads(gzip.decompress(args.compare_trace.read_bytes())))
    else:
        verify(panel)
