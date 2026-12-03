"""Replay stateless worker request frames and measure controller high-water memory."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns


def worker():
    for line in sys.stdin:
        frame = json.loads(line)
        op = frame["op"]
        if op == "hello":
            result = dict(abi=1, stateless_infer=True, step_budget=True)
        elif op == "infer":
            values = frame["request"]["input"]
            result = dict(phase="sum", output=dict(
                length=len(values), total=sum(values), controller=os.getppid(),
                budget=frame["budget_ms"],
            ))
        elif op in ("load", "unload"):
            result = {}
        else:
            raise ValueError(op)
        print(json.dumps({"ok": result}), flush=True)
        if op == "unload":
            break


def trial(binary, root, warmups, requests):
    from tests.integration.service import call
    from tests.runtime.package_checkpoints import serve

    catalog = dict(
        version=1, devices={"cpu": 512}, step_slice_ms=42,
        plugins={"test": dict(program=sys.executable, args=[str(Path(__file__).resolve()), "--worker"])},
        plans=[dict(id="sum", model="sum", tasks=["sum"], compute=["cpu"], plugin="test",
                    resident_mib={"cpu": 1}, session_mib={}, work_mib={})],
    )
    records = []
    with serve(root, catalog, dict(os.environ), binary=binary) as sock:
        for length in (16, 8192, 65536, 262144):
            values = [(i * 47) % 16381 for i in range(length)]
            expected = sum(values)
            samples = []
            for i in range(-warmups, requests):
                start = perf_counter_ns()
                response = call(sock, dict(id=f"{length}-{i}", task="sum", input=values))
                elapsed = (perf_counter_ns() - start) / 1000
                out = response["ok"]
                assert out["total"] == expected and out["length"] == length and out["budget"] == 42
                if i >= 0:
                    samples.append(elapsed)
            status = Path(f"/proc/{out['controller']}/status").read_text().splitlines()
            peak = next(int(line.split()[1]) for line in status if line.startswith("VmHWM:"))
            records.append(dict(length=length, sum=expected, latency_us=samples, peak_rss_kib=peak))
    return records


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for name in ("control", "candidate", "output"):
            parser.add_argument(name, type=Path)
        parser.add_argument("--warmups", type=int, default=4)
        parser.add_argument("--requests", type=int, default=20)
        parser.add_argument("--candidate-first", action="store_true")
        args = parser.parse_args()
        if args.requests < 1 or args.warmups < 0:
            parser.error("provide positive requests and nonnegative warmups")
        runs = []
        order = (("candidate", "control", "control", "candidate", "control", "candidate", "candidate", "control")
                 if args.candidate_first else ("control", "candidate", "candidate", "control") * 2)
        for arm in order:
            with TemporaryDirectory() as tmp:
                runs.append(dict(arm=arm, rows=trial(getattr(args, arm).resolve(), Path(tmp), args.warmups, args.requests)))
        args.output.write_text(json.dumps(runs) + "\n")
