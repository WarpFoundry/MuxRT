"""Compare the first forward through the public service on CPU and CUDA."""

import argparse
import gzip
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from replays.benchmarks.decoder_contention.replay import stage_decision
from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import measured_service


def cpu_catalog(root):
    entry = root / "model.py"
    entry.write_text("def load_model(context):\n    return lambda task, xs: [len(xs), sum(xs)]\n")
    return dict(version=1, devices={"cpu:0": 64},
                plugins={"package": dict(program=sys.executable, args=[str(ROOT / "src/platform/python/runtime/package_worker.py")])},
                plans=[dict(id="test", model="probe", tasks=["sum"], compute=["cpu:0"], plugin="package",
                            resident_mib={"cpu:0": 1}, work_mib={}, session_mib={},
                            options=dict(entry=str(entry), revision="probe"))])


def measure(binary, worker):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        if worker:
            config = dict(models=[dict(path=str(stage_decision(root)), prewarm=False, worker_python=str(worker))])
            task, model = "decision", "decision-probe"
            cases = [({"features": [1.0, 0.0]}, 0), ({"features": [0.0, 1.0]}, 1)]
        else:
            config = cpu_catalog(root)
            task, model = "sum", "probe"
            cases = [(list(range(n)), [n, sum(range(n))]) for n in (1, 64, 4096)]
        env = dict(os.environ, MUXRT_CATALOG_TOOL=str(ROOT / "src/products/muxrt/tools/catalog.py"))
        with measured_service(root, config, env, binary=binary) as (sock, digest):
            (plan,) = call(sock, {"models": True})["plans"]
            rows = []
            for index, (value, expected) in enumerate(cases):
                samples = []
                for i in range(-20, 180):
                    start = perf_counter_ns()
                    reply = call(sock, dict(id=str(i), model=model, task=task, input=value))
                    elapsed = perf_counter_ns() - start
                    assert reply.get("ok") == expected, reply
                    if i >= 0:
                        samples.append(elapsed / 1000)
                input_items = len(value["features"]) if worker else len(value)
                rows.append(dict(case=index, input_items=input_items, expected=expected, latency_us=samples))
            instance = call(sock, {"instances": True})["instances"][plan]
            report = instance.get("load_report") or {}
            fixed = report.get("fixed_memory", {}).get("reserved_mib", {})
            if worker:
                assert fixed and any(k.startswith("cuda:") for k in fixed), report
            return dict(controller_sha256=digest, plan=plan, fixed_mib=fixed, cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("previous", "candidate", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--worker", type=Path, help="run the CUDA decision package with this interpreter")
    args = parser.parse_args()
    order = ["previous", "candidate", "candidate", "previous", "candidate", "previous", "previous", "candidate"]
    results = [dict(arm=arm, **measure(getattr(args, arm).resolve(), args.worker)) for arm in order]
    with gzip.open(args.output, "xt") as stream:
        json.dump(results, stream)
