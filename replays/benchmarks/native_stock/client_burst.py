"""Time streamed or final-only bursts through one JSON-lines client for native and reference services."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from staggered_panel import burst_panel, four_panel, identity, lookup_panel, reduction_receipt, schedule_digest, sequence_groups, varied_bursts


@contextmanager
def memory_samples(proc, report, budget):
    if budget is None:
        yield
        return
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from paired import INTERVAL, Monitor
    monitor = Monitor()
    stop = Event()

    def sample():
        peak = count = 0
        while True:
            used = monitor.sample(proc.pid)
            peak = max(used, peak)
            count += used > 0
            if stop.wait(INTERVAL):
                return dict(budget_mib=budget, peak_bytes=peak, active_samples=count,
                            interval_ms=round(INTERVAL * 1000))

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(sample)
        try:
            yield
        finally:
            stop.set()
            report["gpu_memory"] = pending.result()


def verify_checkpoint(files, release):
    def selected(source):
        return {name: value for name, value in source.items()
                if name.endswith(".safetensors") or name == "config.json"}

    expected = selected(files)
    if ("config.json" not in expected or len(expected) < 2
            or expected != {k: v["sha256"] for k, v in selected(release).items()}):
        raise ValueError("deployed checkpoint differs from requested model")


@contextmanager
def service(model, binary, tmp, report, *, fixed_tokens=None, budget=None, calibrated_bundle=None):
    if binary:
        target = calibrated_bundle or tmp / "model"
        if calibrated_bundle is None:
            subprocess.run([binary, "import", model, target, "--max-sessions", "4"],
                           check=True, stdout=subprocess.DEVNULL)
        deploy = target / "deploy.json"
        catalog = json.loads(subprocess.check_output([binary, "resolve", deploy]))
        if budget is not None:
            plan, = catalog["plans"]
            queue, = plan["compute"]
            domain = catalog["compute_devices"][queue]["pool_domain"]
            if calibrated_bundle is None:
                config = json.loads(deploy.read_text())
                config["memory_limits_mib"] = {domain: budget}
                deploy.write_text(json.dumps(config))
                catalog = json.loads(subprocess.check_output([binary, "resolve", deploy]))
            plan, = catalog["plans"]
            if (plan["compute"] != [queue] or catalog["devices"][domain] != budget
                    or catalog["compute_devices"][queue]["pool_domain"] != domain):
                raise ValueError("native domain or budget changed")
            report["native_limit_mib"] = catalog["devices"][domain]
        plan, = catalog["plans"]
        if calibrated_bundle is not None:
            # Preserve the original deployment and use only timings selected
            # by a fresh resolve against the live pool.
            timing = plan["options"]["muxrt_resolution"].get("layout_timing")
            if not timing or timing["layout"] != plan["options"].get("muxrt_resident_layout"):
                raise ValueError("calibrated layout missing or inconsistent")
            report["layout_timing"] = timing
            report["resident_mib"] = plan["resident_mib"][domain]
        path = tmp / "live.json" if calibrated_bundle is not None else target / "live.json"
        path.write_text(json.dumps(catalog))
        verify_checkpoint(report["files"] if "files" in report else identity(model)["files"], plan["release"])
        report["host_sha256"] = sha256(binary.read_bytes()).hexdigest()
        report["descriptor"] = json.loads((target/"package/plugin.json").read_bytes())
        report.update(reduction_receipt(target, plan))
        if "execution_plan" in plan:
            report.update(execution_plan=plan["execution_plan"], state_spec=plan["state_spec"])
        report.update(worker=sha256((target / "package/worker").read_bytes()).hexdigest(),
                      version=subprocess.check_output([binary, "--version"], text=True).strip(),
                      layout=plan["options"].get("muxrt_resident_layout"),
                      sessions=plan["max_sessions"],
                      context=plan["context"])
        cmd = [binary, "run", path]
    else:
        entry = "client_sglang.py" if report.get("engine") == "sglang" else "client_vllm.py"
        cmd = [sys.executable, Path(__file__).with_name(entry), model]
        if fixed_tokens is not None:
            cmd.append(str(fixed_tokens))
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          start_new_session=budget is not None) as proc:
        with memory_samples(proc, report, budget):
            if not binary:
                receipt = proc.stdout.readline()
                if not receipt:
                    raise RuntimeError(f"{entry} exited before reporting its runtime settings")
                report.update(json.loads(receipt))
            yield proc
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("service failed")


def burst(proc, model, case, count, start_id):
    batch = [dict(id=str(start_id+j), model=model.name, task="generate",
                  input=dict(input_ids=ids, max_new_tokens=count))
             for j, (ids, _) in enumerate(case)]
    packet = json.dumps(batch, separators=(",", ":")).encode() + b"\n"
    start = perf_counter_ns()
    proc.stdin.write(packet)
    proc.stdin.flush()
    replies = [proc.stdout.readline() for _ in batch]
    elapsed = perf_counter_ns() - start
    rows = {row["id"]: row["ok"]["token_ids"] for row in map(json.loads, replies)}
    tokens = [rows[job["id"]] for job in batch]
    if any(len(t) != count for t in tokens):
        raise ValueError("invalid reply length")
    return dict(ns=elapsed, tokens=tokens)


def streamed(proc, model, case, start_id, *, clock=None):
    return stream_jobs(proc, [(model.name, ids, n) for ids, n in case], start_id, clock=clock)


def stream_jobs(proc, jobs, start_id, *, clock=None, priorities=None, stagger=None):
    batch = [dict(id=str(start_id+j), model=name, task="generate",
                  input=dict(input_ids=ids, max_new_tokens=count, stream=True))
             for j, (name, ids, count) in enumerate(jobs)]
    if priorities is not None:
        for request, priority in zip(batch, priorities, strict=True):
            request["priority"] = priority
    split, after = stagger or (len(batch), 0)
    if stagger and (clock is None or not 0 < split < len(batch)
                    or not 0 < after < min(j["input"]["max_new_tokens"] for j in batch[:split])):
        raise ValueError("invalid delayed submission")
    def encode(part):
        return json.dumps(part, separators=(",", ":")).encode() + b"\n"
    packet = encode(batch[:split])
    delayed = encode(batch[split:]) if stagger else None
    rows = {job["id"]: dict(tokens=[], ns=[]) for job in batch}
    pending = set(rows)
    start = perf_counter_ns()
    proc.stdin.write(packet)
    proc.stdin.flush()
    if clock is not None:
        clock["start"] = start
    while pending:
        line = proc.stdout.readline()
        arrival = perf_counter_ns() - start
        frame = json.loads(line)
        key = frame["id"]
        if key not in pending or "error" in frame:
            raise ValueError(f"invalid service response: {frame}")
        row = rows[key]
        tokens = row["tokens"]
        if "delta" in frame:
            delta = frame["delta"]
            if delta["index"] != len(tokens) or "ok" in frame:
                raise ValueError("out-of-order update")
            tokens.append(delta["token_id"])
        else:
            full = frame["ok"]["token_ids"]
            if len(full) != len(tokens)+1 or full[:-1] != tokens:
                raise ValueError("terminal output differs from stream")
            tokens.append(full[-1])
            pending.remove(key)
        row["ns"].append(arrival)
        if delayed and all(len(rows[j["id"]]["tokens"]) >= after for j in batch[:split]):
            clock["submit_ns"] = perf_counter_ns() - start
            proc.stdin.write(delayed)
            proc.stdin.flush()
            delayed = None
    for job in batch:
        if len(rows[job["id"]]["tokens"]) != job["input"]["max_new_tokens"]:
            raise ValueError("truncated token stream")
    return list(rows.values())


def run(model, binary, seed, stream=False, lookup_only=False, width=4, sequence_profile=None, budget=None,
        isolate_first=False, sglang=False, calibrated_bundle=None):
    if calibrated_bundle is not None and (not binary or budget is None):
        raise ValueError("a calibrated replay needs a native binary and explicit pool budget")
    stream = stream or isolate_first
    if sglang and (binary or not stream):
        raise ValueError("SGLang needs streaming and no native binary")
    if lookup_only and sequence_profile:
        raise ValueError("choose one panel")
    if sequence_profile:
        panel, _ = sequence_groups(model, sequence_profile, seed)
    else:
        panel = lookup_panel(model, seed)[0] if lookup_only else four_panel(model, seed)
    if width is None:
        if not stream or lookup_only or sequence_profile:
            raise ValueError("varying width requires the mixed streaming panel")
        panel, _ = varied_bursts(panel)
    else:
        panel = burst_panel(panel, width)
    report = dict(identity(model), seed=seed, schedule=schedule_digest(panel),
                  engine="muxrt" if binary else "sglang" if sglang else "vllm", trials=[])
    if isolate_first:
        report["single"] = []
        report["starts"] = dict(single=[], trials=[])
    with TemporaryDirectory() as tmp, service(
            model, binary, Path(tmp), report, budget=budget, calibrated_bundle=calibrated_bundle) as proc:
        key = 0
        for i, case in enumerate([panel[0]] + panel, -1):
            if stream:
                jobs = [("trials", case)]
                if isolate_first:
                    jobs.insert(i % 2, ("single", [(ids, 1) for ids, _ in case]))
                for field, requests in jobs:
                    clock = {}
                    rows = streamed(proc, model, requests, key, clock=clock)
                    key += len(requests)
                    if i >= 0:
                        report[field].append(rows)
                        if isolate_first:
                            report["starts"][field].append(clock["start"])
                continue
            trial = {}
            for n in ((1, 64) if i % 2 == 0 else (64, 1)):
                trial[str(n)] = burst(proc, model, case, n, key)
                key += len(case)
            if i >= 0:
                report["trials"].append(trial)
        if binary and isolate_first:
            proc.stdin.write(b'{"instances":true}\n')
            proc.stdin.flush()
            state, = json.loads(proc.stdout.readline())["instances"].values()
            if state["state"] != "ready":
                raise ValueError("expected one ready native instance")
            loaded = state["load_report"]
            report["loaded"] = {k: loaded[k] for k in ("weights", "kv_dtype", "kv_bytes", "page_tokens")}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    engines = parser.add_mutually_exclusive_group()
    engines.add_argument("--binary", type=Path, help="installed MuxRT, default reference is vLLM")
    engines.add_argument("--sglang", action="store_true", help="use the external SGLang streaming adapter")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--isolate-first", action="store_true",
                        help="pair one-output requests with 64-token streams, alternating order")
    widths = parser.add_mutually_exclusive_group()
    widths.add_argument("--vary-width", dest="width", action="store_const", const=None,
                        help="cycle through one to four requests on the mixed streaming panel")
    widths.add_argument("--width", choices=(1, 2, 4), type=int,
                        help="active requests per burst, keeping four slots and the same KV budget")
    parser.set_defaults(width=4)
    panels = parser.add_mutually_exclusive_group()
    panels.add_argument("--lookup-only", action="store_true")
    panels.add_argument("--sequence-profile", type=Path, help="32 exact-answer prompts using this chat profile")
    parser.add_argument("--seed", type=int, default=408024)
    parser.add_argument("--budget-mib", type=int, help="cap native planning and sample both service process groups")
    parser.add_argument("--calibrated-bundle", type=Path,
                        help="reuse a tuned native import with its original pool budget")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.model, args.binary, args.seed, args.stream, args.lookup_only, args.width, args.sequence_profile, args.budget_mib, args.isolate_first, args.sglang, args.calibrated_bundle)) + "\n")
