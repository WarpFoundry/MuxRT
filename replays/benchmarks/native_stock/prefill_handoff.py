"""Inject a warm four-request opening during a long prefill."""
import json
import os
from pathlib import Path
import subprocess
from argparse import ArgumentParser
from time import perf_counter_ns, sleep

from shared_placement import describe, memory_samples, sequence_groups, sha256


def submit(proc, jobs):
    packet = json.dumps(jobs, separators=(",", ":")).encode() + b"\n"
    start = perf_counter_ns()
    proc.stdin.write(packet)
    proc.stdin.flush()
    return start


def burst(proc, group, offset, delay_ms=4):
    jobs = [dict(id=str(offset+i), model=model, task="generate", trace=True,
                 input=dict(input_ids=ids, max_new_tokens=length))
            for i, (model, ids, length) in enumerate(group)]
    start = submit(proc, jobs[:1])
    sleep(delay_ms / 1000)
    delayed = submit(proc, jobs[1:])
    results = {}
    for _ in jobs:
        line = proc.stdout.readline()
        now = perf_counter_ns()
        row = json.loads(line)
        if "ok" not in row:
            raise ValueError(row)
        results[row["id"]] = dict(tokens=row["ok"]["token_ids"], ns=now-start,
                                  trace=[[t.get(key) for key in ("turn", "phase", "tokens", "dispatch_us",
                                         "finish_us", "yield_requested_us")] for t in row["trace"] if "turn" in t])
    return dict(delay=delayed-start, rows=[results[j["id"]] for j in jobs])


def main(binary, root, long, short, output, baseline=None, sweep=False):
    if os.getenv("MUXRT_COOPERATIVE_YIELD") != "1":
        raise ValueError("enable cooperative worker yields")
    paths = [baseline or root/"noauto.json", root/"auto.json"]
    catalogs = [json.loads(path.read_text()) for path in paths]
    plans = [describe(c, [long, short], 7100) for c in catalogs]
    slack = catalogs[1]["plans"][1].get("opening_slack_us", {})
    if baseline:
        for before, after in zip(*[c["plans"] for c in catalogs], strict=True):
            workers = [plan["release"].pop("worker") for plan in (before, after)]
            if workers[0]["sha256"] == workers[1]["sha256"]:
                raise ValueError("expected distinct workers")
    else:
        catalogs[1]["plans"][1].pop("opening_slack_us")
    if catalogs[0] != catalogs[1]:
        raise ValueError("catalog mismatch")
    seed = 20261224 if sweep else 20261223
    plugins = Path("extensions/dense-cuda")
    a, b = [sequence_groups(m, plugins/p/"plugin.json", seed)[0]
            for m, p in [(long, "qk-norm"), (short, "plain")]]
    panel = [[(long.name, (x[0][0]*960)[:960], 8)] + [(short.name, ids, 1) for ids, _ in y]
             for x, y in zip(a, b, strict=True)]
    data = dict(seed=seed, plans=plans, slack=slack, binary=sha256(binary.read_bytes()).hexdigest(),
                prompts=sha256(json.dumps(panel).encode()).hexdigest(), runs=[])
    data["delays_ms"] = [2*i if sweep else 4 for i in range(1, len(panel)+1)]
    for index in (0, 1, 1, 0):
        run = dict(start=perf_counter_ns(), placement=index)
        with subprocess.Popen([binary, "run", paths[index]], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, start_new_session=True) as proc:
            try:
                with memory_samples(proc, run, 7100):
                    burst(proc, panel[0], 0)
                    run["trials"] = [burst(proc, g, i*5, data["delays_ms"][i-1])
                                     for i, g in enumerate(panel, 1)]
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError("service failed")
        run["end"] = perf_counter_ns()
        print(index, [round((max(r["ns"] for r in t["rows"][1:])-t["delay"])/1e6, 2)
                      for t in run["trials"]], run["trials"][0]["rows"][0]["trace"][:2], flush=True)
        data["runs"].append(run)
    output.write_text(json.dumps(data))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("binary", "root", "long", "short", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--baseline", type=Path, help="compare two workers with identical slack")
    parser.add_argument("--sweep", action="store_true", help="vary submission delays from 2 to 16 ms")
    main(**vars(parser.parse_args()))
