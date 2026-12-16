"""Inject foreground bursts at fixed times or decode milestones in both binary orders."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter_ns, sleep

from client_burst import memory_samples
from shared_placement import describe
from staggered_panel import sequence_groups

CASES = {20261225: range(4, 64, 8), 20261226: range(6, 64, 8)}
BUDGET = 7100
PERIODS_MS = (40, 30, 24, 20, 20, 24, 30, 40)
FOREGROUND_GROUPS = 32
BACKGROUND_TOKENS = 320
FIRST_MS = 30


def packet(model, case, start, length):
    jobs = [dict(id=str(start+i), model=model, task="generate", trace=True,
                 input=dict(input_ids=ids, max_new_tokens=length, stream=True))
            for i, (ids, _) in enumerate(case)]
    return json.dumps(jobs, separators=(",", ":")).encode() + b"\n"


def burst(proc, packets, after, period_ms=None):
    if period_ms is None:
        return collect(proc, packets, after, None, None)
    # Follow absolute deadlines independently of response delivery.
    with ThreadPoolExecutor(1) as writer:
        return collect(proc, packets, after, period_ms, writer)


def collect(proc, packets, after, period_ms, writer):
    rows = [dict(tokens=[], ns=[]) for _ in range(4*len(packets))]
    pending = set(range(len(rows)))
    background = BACKGROUND_TOKENS if writer else 64
    sent = []
    start = perf_counter_ns()

    def send():
        index = len(sent)
        sent.append(perf_counter_ns()-start)
        proc.stdin.write(packets[index])
        proc.stdin.flush()

    def inject():
        for i in range(len(packets)-1):
            target = start + (FIRST_MS + i*period_ms)*1_000_000
            sleep(max(0, target-perf_counter_ns()) / 1e9)
            send()

    send()
    future = writer.submit(inject) if writer else None
    while pending:
        line = proc.stdout.readline()
        now = perf_counter_ns()-start
        frame = json.loads(line)
        i = int(frame["id"])
        if i not in pending or i//4 >= len(sent) or "error" in frame:
            raise ValueError(frame)
        row = rows[i]
        tokens = row["tokens"]
        if "delta" in frame:
            delta = frame["delta"]
            if delta["index"] != len(tokens) or "ok" in frame:
                raise ValueError("out-of-order stream")
            tokens.append(delta["token_id"])
        else:
            full = frame["ok"]["token_ids"]
            if full[:-1] != tokens or len(full) != (background if i < 4 else 1):
                raise ValueError("truncated or inconsistent stream")
            tokens.append(full[-1])
            row["turns"] = [[x["turn"], x["dispatch_us"], x["finish_us"],
                             x.get("yield_requested_us"), x["phase"], x["tokens"]] for x in frame["trace"] if "turn" in x]
            pending.remove(i)
        row["ns"].append(now)
        if not writer and len(sent) < len(packets) and min(len(r["tokens"]) for r in rows[:4]) >= after[len(sent)-1]:
            send()
    if future:
        future.result()
        return dict(sent=sent, rows=rows, period_ms=period_ms)
    return dict(sent=sent, rows=rows)


def main(old, new, catalog, long, short, output, alternate, seed, fixed):
    after = CASES[seed]
    if os.environ.get("MUXRT_COOPERATIVE_YIELD") != "1" or os.environ.get("MUXRT_POLICY") != "interactive":
        raise ValueError("requires the interactive policy and cooperative yields")
    config = json.loads(catalog.read_text())
    plans = describe(config, [long, short], BUDGET)
    slack = [p["opening_slack_us"]["generate"] for p in config["plans"]]
    catalogs = [catalog, alternate or catalog]
    other = json.loads(catalogs[1].read_text())
    second = describe(other, [long, short], BUDGET)
    if alternate:
        for a, b in zip(config["plans"], other["plans"], strict=True):
            if a["release"].pop("worker")["sha256"] == b["release"].pop("worker")["sha256"]:
                raise ValueError("unchanged worker")
        if config != other:
            raise ValueError("catalog changed outside worker")
    groups = [sequence_groups(m, Path("extensions/dense-cuda")/p/"plugin.json", seed)[0]
              for m, p in [(long, "qk-norm"), (short, "plain")]]
    if any(len(g) != 8 or any(len(c) != 4 for c in g) for g in groups):
        raise ValueError("expected eight four-request groups")
    periods = PERIODS_MS if fixed else (None,)*8
    count = FOREGROUND_GROUPS if fixed else 8
    panel = [[packet(long.name, case, 0, BACKGROUND_TOKENS if fixed else 64)] +
             [packet(short.name, groups[1][(k+i)%8], 4+4*i, 1) for i in range(count)]
             for k, case in enumerate(groups[0])]
    report = dict(plans=[plans, second], slack=slack, seed=seed, after=list(after),
                  binaries=[sha256(b.read_bytes()).hexdigest() for b in (old, new)],
                  packets=sha256(b"".join(p for case in panel for p in case)).hexdigest(), runs=[])
    if fixed:
        report.pop("after")
        report["periods_ms"] = periods
    for index in (0, 1, 1, 0):
        run = dict(index=index, start=perf_counter_ns())
        with subprocess.Popen([(old, new)[index], "run", catalogs[index]], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, start_new_session=True) as proc:
            try:
                with memory_samples(proc, run, BUDGET):
                    burst(proc, panel[0], after, periods[0])
                    run["trials"] = [burst(proc, packets, after, ms) for packets, ms in zip(panel, periods, strict=True)]
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError("service failed")
        run["end"] = perf_counter_ns()
        report["runs"].append(run)
        print(index, run["gpu_memory"], flush=True)
    output.write_text(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "new", "catalog", "long", "short", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--fixed", action="store_true", help="send at fixed wall-clock intervals")
    parser.add_argument("--alternate", type=Path)
    parser.add_argument("--seed", type=int, choices=CASES, default=20261225)
    main(**vars(parser.parse_args()))
