"""Time final-only bursts through one JSON-lines client for both services."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from staggered_panel import four_panel, identity, reduction_receipt, schedule_digest


@contextmanager
def service(model, binary, tmp, report):
    if binary:
        target = tmp / "model"
        subprocess.run([binary, "import", model, target, "--max-sessions", "4"],
                       check=True, stdout=subprocess.DEVNULL)
        deploy = target / "deploy.json"
        catalog = json.loads(subprocess.check_output([binary, "resolve", deploy]))
        plan, = catalog["plans"]
        path = target / "live.json"
        path.write_text(json.dumps(catalog))
        report.update(reduction_receipt(target, plan))
        report.update(worker=sha256((target / "package/worker").read_bytes()).hexdigest(),
                      version=subprocess.check_output([binary, "--version"], text=True).strip(),
                      layout=plan["options"].get("muxrt_resident_layout"),
                      sessions=plan["max_sessions"],
                      context=json.loads((target / "package/muxrt_model.json").read_text())["targets"]["cuda"]["context"])
        cmd = [binary, "run", path]
    else:
        cmd = [sys.executable, Path(__file__).with_name("client_vllm.py"), model]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        if not binary:
            report.update(json.loads(proc.stdout.readline()))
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


def run(model, binary, seed):
    panel = four_panel(model, seed)
    report = dict(identity(model), seed=seed, schedule=schedule_digest(panel),
                  engine="muxrt" if binary else "vllm", trials=[])
    with TemporaryDirectory() as tmp, service(model, binary, Path(tmp), report) as proc:
        key = 0
        for i, case in enumerate([panel[0]] + panel, -1):
            trial = {}
            for n in ((1, 64) if i % 2 == 0 else (64, 1)):
                trial[str(n)] = burst(proc, model, case, n, key)
                key += len(case)
            if i >= 0:
                report["trials"].append(trial)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, help="installed MuxRT, omit for vLLM")
    parser.add_argument("--seed", type=int, default=408024)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.model, args.binary, args.seed)) + "\n")
