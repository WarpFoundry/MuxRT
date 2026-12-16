"""Compare isolated fixed-pool generation with two native KV pressure policies."""
import argparse
from copy import deepcopy
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Timer


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trial(host, catalog, mode, *, saturated=False, policy=None):
    config = deepcopy(catalog)
    config["prewarm"] = []
    background, front = config["plans"]
    device, = background["compute"]
    repeated = mode in ("instance", "session")
    arrivals = {12: "front", 72: "second", 132: "third"} if repeated else {12: "front"}
    if saturated:
        arrivals = {12: "front"}
    config["evict_idle_fixed"] = repeated or mode == "swap"
    budget = sum(p["resident_mib"][device] for p in config["plans"]) + 16 - 64
    config["devices"][device] = budget
    if mode == "control":
        config["plans"] = [background]
    else:
        for plan in config["plans"] if repeated else [background]:
            plan.pop("fixed_memory")
            plan["options"]["kv_swap_mib"] = 64
            plan["resident_mib"]["cpu:0"] += 64
            if repeated:
                plan["options"]["kv_swap_scope"] = mode
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "catalog.json"
        path.write_text(json.dumps(config))
        with subprocess.Popen([host, "run", path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, env=dict(os.environ, MUXRT_POLICY=policy) if policy else None) as proc:
            width = 4 if saturated else 1
            limits = (96, 64) if saturated else (192, 4)

            def submit(plan, group):
                jobs = []
                urgent = group != "held" and not saturated
                for i in range(width):
                    request = dict(id=group + str(i) if saturated else group,
                                   model=plan["model"], task="generate", trace=True,
                                   priority=9 if urgent else 0,
                                   input=dict(input_ids=[1, 2, 3, 4] * 32 + [11 + i],
                                              max_new_tokens=limits[0 if group == "held" else 1], stream=True))
                    if urgent:
                        request["deadline_ms"] = 10000
                    jobs.append(request)
                print(json.dumps(jobs), file=proc.stdin, flush=True)

            groups = ["held"] if mode == "control" else ["held", *arrivals.values()]
            streams = {group + str(i) if saturated else group: []
                       for group in groups for i in range(width)}
            pending = dict(arrivals) if mode != "control" else {}
            report = {}
            watchdog = Timer(45, proc.kill)
            watchdog.start()
            try:
                submit(background, "held")
                while len(report) < len(streams):
                    row = json.loads(proc.stdout.readline())
                    if "error" in row:
                        raise ValueError(row["error"])
                    key = row["id"]
                    tokens = streams[key]
                    if "delta" in row:
                        if row["delta"]["index"] != len(tokens):
                            raise ValueError("discontinuous stream")
                        tokens.append(row["delta"]["token_id"])
                        if key.startswith("held") and len(tokens) in pending and all(
                                len(v) >= len(tokens) for k, v in streams.items() if k.startswith("held")):
                            submit(front, pending.pop(len(tokens)))
                    else:
                        if row["ok"]["token_ids"][:-1] != tokens or key in report:
                            raise ValueError("inconsistent final tokens")
                        report[key] = row
                proc.stdin.close()
                if proc.wait(timeout=10):
                    raise RuntimeError("service failed")
            finally:
                watchdog.cancel()
                if proc.poll() is None:
                    proc.kill()
    return dict(mode=mode, budget=budget, device=device, replies=report)


def collect(host, worker, path, modes=("control", "swap", "pin"), *, saturated=False, policy=None):
    config = json.loads(path.read_text())
    for p in config["plans"]:
        p["release"]["worker"].update(source=str(worker), sha256=digest(worker))
    files = {p["id"]: {k: v["sha256"] for k, v in p["release"].items()} for p in config["plans"]}
    rows = []
    for mode in modes:
        for _ in range(2):
            rows.append(trial(host, config, mode, saturated=saturated, policy=policy))
            config["plans"].reverse()
    return dict(host=digest(host), files=files, rows=rows)


def verify(data):
    references = {}
    seen = set()
    if len(data["files"]) != 2 or len({v["worker"] for v in data["files"].values()}) != 1:
        raise ValueError("expected two checkpoints on one worker")
    if len({(r["device"], r["budget"]) for r in data["rows"]}) != 1:
        raise ValueError("device or budget changed")
    for trial_row in data["rows"]:
        replies, mode = trial_row["replies"], trial_row["mode"]
        bg = replies["held"]
        plan = bg["plan"]
        tokens = bg["ok"]["token_ids"]
        if len(tokens) != 192 or (mode, plan) in seen:
            raise ValueError("duplicate or truncated generation")
        seen.add((mode, plan))
        if mode == "control":
            if len(replies) != 1 or any(t["phase"] == "cache_wait" for t in bg["trace"]):
                raise ValueError("invalid isolated control")
            references[plan] = tokens
            continue
        fg = replies["front"]
        if (fg["plan"] == plan or references[plan] != tokens
                or fg["ok"]["token_ids"] != references[fg["plan"]][:4]):
            raise ValueError("changed generation")
        waits = [t for t in bg["trace"] if t["phase"] == "cache_wait"]
        if not bg["trace"][11]["finish_us"] <= fg["request_accepted_us"] < bg["trace"][-1]["finish_us"]:
            raise ValueError("no competition")
        if mode == "pin":
            owner = fg["instance_lifecycle"][plan]
            if (waits or "last_memory_trim" in owner or "last_unload" not in owner
                    or fg["trace"][0]["dispatch_us"] < bg["trace"][-1]["finish_us"]):
                raise ValueError("pinned plan stranded the active owner")
            print(plan.split("@")[0], "pin deferred until completion")
            continue
        owner = bg["instance_lifecycle"][plan]
        trim, grant = owner["last_memory_trim"], owner["last_cache_grant"]
        if ("last_unload" in owner or "last_park" in owner or len(waits) != 1
                or trim["confirmed_mib"] != 64 or trim["report"]["cache_released_mib"] != 64
                or grant["granted_mib"] != 64 or grant["remaining_debt_mib"] != 0
                or "last_unload" not in bg["instance_lifecycle"][fg["plan"]]):
            raise ValueError("invalid trim, retirement or restoration")
        def allocated(step):
            return step["resources"]["resident_pool_bytes"][trial_row["device"]]["allocated"]
        first, last = bg["trace"][0], bg["trace"][-1]
        if (trim != fg["instance_lifecycle"][plan]["last_memory_trim"]
                or trim["domain"] != trial_row["device"] or grant["domain"] != trial_row["device"]
                or trim["requested_mib"] != 64 or waits[0]["tokens"] != 0
                or not first["resources"]["resident_pool_bytes"][trial_row["device"]]["restore_before_step"]
                or allocated(first) - allocated(waits[0]) != 64 << 20 or allocated(first) != allocated(last)
                or not first["finish_us"] < fg["trace"][0]["dispatch_us"]
                < fg["trace"][-1]["finish_us"] < last["dispatch_us"]):
            raise ValueError("foreground did not interrupt live KV")
        print(plan.split("@")[0], "trim ms", round(trim["ms"], 3),
              "restore and step ms", round(grant["grant_and_step_ms"], 3))
    if seen != {(mode, p) for mode in ("control", "pin", "swap") for p in data["files"]}:
        raise ValueError("incomplete panel")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", type=Path, nargs=3, metavar=("HOST", "WORKER", "CATALOG"))
    args = parser.parse_args()
    if args.run:
        if os.getenv("MUXRT_POLICY") != "interactive" or os.getenv("MUXRT_COOPERATIVE_YIELD") != "1":
            parser.error("enable interactive policy and cooperative yields")
        panel = collect(*(p.resolve() for p in args.run))
        args.output.write_bytes(gzip.compress(json.dumps(panel).encode(), mtime=0))
    verify(json.loads(gzip.decompress(args.output.read_bytes())))
