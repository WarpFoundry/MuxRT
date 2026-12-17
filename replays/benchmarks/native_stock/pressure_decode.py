"""Exercise host cancellation, slot reuse and unload with a live displaced KV partition."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Timer
from time import monotonic, sleep

from decode_load import graph_mode, verify as verify_load
from decode_steps import prompt
from live_kv import digest
from paired import Monitor


def pressure(config):
    config.update(prewarm=[], evict_idle_fixed=True)
    device, = config["plans"][0]["compute"]
    config["devices"][device] = sum(p["resident_mib"][device] for p in config["plans"]) - 48
    for p in config["plans"]:
        if p["compute"] != [device] or p["max_sessions"] != 4:
            raise ValueError("expected four slots on one GPU")
        p.pop("fixed_memory")
        p["options"].update(kv_swap_mib=64, kv_swap_scope="session")
        p["resident_mib"]["cpu:0"] += 64
    return device


def send(proc, value):
    print(json.dumps(value), file=proc.stdin, flush=True)


def receive(proc):
    row = json.loads(proc.stdout.readline())
    if "error" in row and row["error"] != "cancelled":
        raise ValueError(str(row)[:350])
    return row


def call(proc, value):
    send(proc, value)
    return receive(proc)


def batch(plan, group, length, stream=False):
    return [dict(id=f"{group}-{i}", model=plan["model"], task="generate", trace=True,
                 priority=8 if group == "front" else 0,
                 input=dict(input_ids=prompt(0, i), max_new_tokens=length, stream=stream,
                            decode_steps="auto")) for i in range(4)]


def replay(proc, plan):
    send(proc, batch(plan, "held", 32))
    return sorted((receive(proc) for _ in range(4)), key=lambda r: r["id"])


def interrupt(proc, bg, fg, cancel):
    send(proc, batch(bg, "held", 32, True))
    seen = {f"{group}-{i}": [] for group in ("held", "front") for i in range(4)}
    replies, acks = {}, {}
    submitted = interrupted = False
    snapshot = None
    while len(replies) < 8 or (cancel and len(acks) < 4) or snapshot is None:
        row = receive(proc)
        if "owners" in row:
            snapshot = row
            continue
        key = row["id"]
        if row.get("cancel_requested"):
            acks[key] = row
            continue
        if "delta" not in row:
            if key in replies or (key.startswith("held") and not interrupted):
                raise ValueError("duplicate or premature completion")
            replies[key] = row
            continue
        delta = row["delta"]
        if delta["index"] != len(seen[key]) or key in replies:
            raise ValueError("discontinuous stream")
        seen[key].append(delta["token_id"])
        if not submitted and min(len(seen[f"held-{i}"]) for i in range(4)) >= 12:
            send(proc, batch(fg, "front", 32, True))
            submitted = True
        if not interrupted and key.startswith("front"):
            send(proc, {"resources": True})
            if cancel:
                for i in range(4):
                    send(proc, {"cancel": f"held-{i}"})
            interrupted = True
    return dict(streams=seen, replies=replies, acks=acks, during=snapshot,
                after=call(proc, {"resources": True}))


def trial(host, path, plans):
    monitor = Monitor()
    with subprocess.Popen([host, "run", path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          start_new_session=True, text=True) as proc:
        timer = Timer(60, proc.kill)
        timer.start()
        try:
            bg, fg = plans
            baseline = replay(proc, bg)
            result = interrupt(proc, bg, fg, True)
            result.update(baseline=baseline, reused=replay(proc, bg))
            result["active_bytes"] = monitor.sample(proc.pid)
            result["stop"] = [call(proc, {"stop_model": p["id"]}) for p in plans]
            end = monotonic() + 5
            while True:
                resources = call(proc, {"resources": True})
                used = monitor.sample(proc.pid)
                if not resources["owners"] and not used:
                    break
                if monotonic() > end:
                    raise ValueError(f"resources still held: {used} {str(resources)[:300]}")
                sleep(.01)
            result.update(empty=resources, unloaded_bytes=used, restarted=replay(proc, bg))
            result["resumed"] = interrupt(proc, bg, fg, False)
            proc.stdin.close()
            if proc.wait(timeout=10):
                raise RuntimeError("service failed")
            return result
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()


def collect(host, worker, catalog):
    config = json.loads(catalog.read_text())
    device = pressure(config)
    config["step_slice_ms"] = 24
    plans = config["plans"]
    for p in plans:
        p["release"]["worker"].update(source=str(worker), sha256=digest(worker))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "catalog.json"
        path.write_text(json.dumps(config))
        return dict(host=digest(host), worker=digest(worker), device=device,
                    graph_segments=graph_mode(),
                    budget=config["devices"][device],
                    files={p["id"]: {k: v["sha256"] for k, v in p["release"].items()} for p in plans},
                    runs=[trial(host, path, order) for order in (plans, plans[::-1])])


def check_overlap(panel, bg, fg, device, budget, expected, cancel):
    held = {f"held-{i}" for i in range(4)}
    keys = held | {f"front-{i}" for i in range(4)}
    if set(panel["streams"]) != keys:
        raise ValueError("missing stream")
    if set(panel["acks"]) != (held if cancel else set()) or set(panel["replies"]) != keys:
        raise ValueError("missing cancellation or terminal response")
    during = panel["during"]
    domain = during["domains"][device]
    if domain["limit_mib"] != budget or domain["reserved_mib"] != budget:
        raise ValueError("memory pressure not reached")
    sessions = {o["request"]: o["plan"] for o in during["owners"] if o["kind"] == "session"}
    if sessions != {k: bg if k in held else fg for k in keys}:
        raise ValueError("missing overlapping sessions")
    residents = {o["plan"]: o for o in during["owners"] if o["kind"] == "resident"}
    if set(residents) != {bg, fg}:
        raise ValueError("missing resident")
    trim = panel["replies"]["front-0"]["instance_lifecycle"][bg]["last_memory_trim"]
    if (trim["domain"] != device or trim["confirmed_mib"] != 64
            or trim["report"]["cache_released_mib"] != 64
            or trim["report"]["resident_pool_bytes"][device]["allocated"]
            != residents[bg]["resident_pool_bytes"][device]["allocated"]):
        raise ValueError("missing physical KV release")
    if sorted((o["kind"], o["plan"]) for o in panel["after"]["owners"]) != sorted(
            [("resident", bg), ("resident", fg)]):
        raise ValueError("leaked owner after terminal replies")
    for key, row in panel["replies"].items():
        plan = bg if key in held else fg
        stream = panel["streams"][key]
        reference = expected[plan][int(key[-1])]
        if key != row["id"] or stream != reference[:len(stream)]:
            raise ValueError("changed stream")
        if cancel and key in held:
            ack = panel["acks"][key]
            if (ack["id"] != key or not ack["cancel_requested"] or row["error"] != "cancelled"
                    or "ok" in row or not 12 <= len(stream) < 32):
                raise ValueError("invalid cancellation")
        elif row["plan"] != plan or row["ok"]["token_ids"] != reference or stream != reference[:-1]:
            raise ValueError("changed completed output")


def verify(data):
    device = data["device"]
    runs = data["runs"]
    expected = {r["baseline"][0]["plan"]: [row["ok"]["token_ids"] for row in r["baseline"]]
                for r in runs}
    if (len(runs) != 2 or len(expected) != 2 or set(expected) != set(data["files"])
            or any(f["worker"] != data["worker"] for f in data["files"].values())):
        raise ValueError("need both placements on one worker")
    for r in runs:
        bg = r["baseline"][0]["plan"]
        fg, = set(expected) - {bg}
        for group in ("baseline", "reused", "restarted"):
            if len(r[group]) != 4:
                raise ValueError("incomplete slot reuse")
            for i, row in enumerate(r[group]):
                if (row["plan"] != bg or row["id"] != f"held-{i}" or len(row["ok"]["token_ids"]) != 32
                        or row["ok"]["token_ids"] != expected[bg][i]):
                    raise ValueError("incorrect replay")
        for panel, cancelled in ((r, True), (r["resumed"], False)):
            check_overlap(panel, bg, fg, device, data["budget"], expected, cancelled)
            group = r["reused"] if cancelled else [panel["replies"][f"held-{i}"] for i in range(4)]
            last = max(group, key=lambda row: row["trace"][-1]["finish_us"])
            grant = last["instance_lifecycle"][bg]["last_cache_grant"]
            waits = [t for row in group for t in row["trace"] if t["phase"] == "cache_wait"]
            if (not waits or any(t["tokens"] or t["resources"]["cache_wait_domain"] != device for t in waits)
                    or grant["domain"] != device or grant["granted_mib"] != 64 or grant["remaining_debt_mib"]):
                raise ValueError("missing restore")
            if not cancelled:
                for row in group:
                    committed = 0
                    for step in row["trace"]:
                        if step["phase"] == "cache_wait":
                            if not 12 <= committed < 32:
                                raise ValueError("expected a displaced live decode")
                            continue
                        committed += step["tokens"]
                        if step["resources"]["cached_tokens"] != (63 + committed if committed else 0):
                            raise ValueError("bad KV position after resume")
                    if committed != 32:
                        raise ValueError("missing committed work")
        if (not r["active_bytes"] or r["unloaded_bytes"] or r["empty"]["owners"]
                or any(d["reserved_mib"] for d in r["empty"]["domains"].values())
                or r["stop"] != [dict(plan=p, state="stopping") for p in (bg, fg)]):
            raise ValueError("unreleased model state")
        print(bg.split("@")[0], "cancel, reuse, unload, restart and live restore verified")


def compare(report, resident, limited):
    if (resident.get("previous_worker") != limited.get("previous_worker")
            or resident.get("graph_segments") != limited.get("graph_segments")
            or report.get("graph_segments") != resident.get("graph_segments")):
        raise ValueError("different worker control or graph checkpoint policy")
    for field in ("host", "worker", "models", "releases", "duration", "slice_ms"):
        if resident[field] != limited[field]:
            raise ValueError(f"changed {field}")
    if (resident["runs"][0]["gpu_memory"]["budget_mib"] <= report["budget"]
            or limited["runs"][0]["gpu_memory"]["budget_mib"] != report["budget"]
            or limited["host"] != report["host"] or limited["worker"] != report["worker"]):
        raise ValueError("unexpected service or memory budget")
    control = verify_load(resident)
    if verify_load(limited) != control:
        raise ValueError("pressure changed output")
    for direction, row in enumerate(report["runs"]):
        plan = row["baseline"][0]["plan"]
        if (plan.split("@")[0] != limited["models"][direction]
                or report["files"][plan] != limited["releases"][direction]):
            raise ValueError("changed plan")
        for slot, reply in enumerate(row["baseline"]):
            if reply["ok"]["token_ids"] != control[direction, f"0-0-{slot}"][:32]:
                raise ValueError("different output from resident control")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", nargs=3, type=Path, metavar=("HOST", "WORKER", "CATALOG"))
    mode.add_argument("--write-catalog", type=Path, metavar="SOURCE")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("RESIDENT", "LIMITED"))
    args = parser.parse_args()
    if args.write_catalog:
        config = json.loads(args.write_catalog.read_text())
        pressure(config)
        with args.output.open("x") as out:
            json.dump(config, out)
    else:
        if args.run:
            report = collect(*(p.resolve() for p in args.run))
            args.output.write_bytes(gzip.compress(json.dumps(report).encode(), mtime=0))
        panel = json.loads(gzip.decompress(args.output.read_bytes()))
        verify(panel)
        if args.compare:
            compare(panel, *(json.loads(gzip.decompress(p.read_bytes())) for p in args.compare))
