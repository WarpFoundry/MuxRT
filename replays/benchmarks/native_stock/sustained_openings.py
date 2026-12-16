"""Inject eight foreground bursts during one four-session decode, in both binary orders."""
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter_ns

from client_burst import memory_samples
from shared_placement import describe
from staggered_panel import sequence_groups

CASES = {20261225: range(4, 64, 8), 20261226: range(6, 64, 8)}
BUDGET = 7100


def packet(model, case, start, length):
    jobs = [dict(id=str(start+i), model=model, task="generate", trace=True,
                 input=dict(input_ids=ids, max_new_tokens=length, stream=True))
            for i, (ids, _) in enumerate(case)]
    return json.dumps(jobs, separators=(",", ":")).encode() + b"\n"


def burst(proc, packets, after):
    rows = [dict(tokens=[], ns=[]) for _ in range(4*len(packets))]
    pending = set()
    sent = []
    start = perf_counter_ns()

    def send():
        index = len(sent)
        sent.append(perf_counter_ns()-start)
        proc.stdin.write(packets[index])
        proc.stdin.flush()
        pending.update(range(4*index, 4*index+4))

    send()
    while pending:
        line = proc.stdout.readline()
        now = perf_counter_ns()-start
        frame = json.loads(line)
        i = int(frame["id"])
        if i not in pending or "error" in frame:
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
            if full[:-1] != tokens or len(full) != (64 if i < 4 else 1):
                raise ValueError("truncated or inconsistent stream")
            tokens.append(full[-1])
            row["turns"] = [[x["turn"], x["dispatch_us"], x["finish_us"],
                             x.get("yield_requested_us"), x["phase"], x["tokens"]] for x in frame["trace"] if "turn" in x]
            pending.remove(i)
        row["ns"].append(now)
        if len(sent) < len(packets) and min(len(r["tokens"]) for r in rows[:4]) >= after[len(sent)-1]:
            send()
    return dict(sent=sent, rows=rows)


def main(old, new, catalog, long, short, output, alternate, seed):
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
    panel = [[packet(long.name, case, 0, 64)] +
             [packet(short.name, groups[1][(k+i)%8], 4+4*i, 1) for i in range(8)]
             for k, case in enumerate(groups[0])]
    report = dict(plans=[plans, second], slack=slack, seed=seed, after=list(after),
                  binaries=[sha256(b.read_bytes()).hexdigest() for b in (old, new)],
                  packets=sha256(b"".join(p for case in panel for p in case)).hexdigest(), runs=[])
    for index in (0, 1, 1, 0):
        run = dict(index=index, start=perf_counter_ns())
        with subprocess.Popen([(old, new)[index], "run", catalogs[index]], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, start_new_session=True) as proc:
            try:
                with memory_samples(proc, run, BUDGET):
                    burst(proc, panel[0], after)
                    run["trials"] = [burst(proc, packets, after) for packets in panel]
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
    parser.add_argument("--alternate", type=Path)
    parser.add_argument("--seed", type=int, choices=CASES, default=20261225)
    main(**vars(parser.parse_args()))
