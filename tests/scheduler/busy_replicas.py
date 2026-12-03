"""Check which of two active CPU/CUDA workers yields for an unpinned arrival."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory

from tests.integration.service import call
from tests.runtime.delayed_worker_reply import wait_file
from tests.runtime.package_checkpoints import serve


def run(binary, python, protected):
    devices = ("cpu:0", "cuda:0")
    preferred = "cuda:0" if protected else "cpu:0"
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        plugin = dict(program=str(python), args=[str(Path(__file__).with_name("replica_yield.py").resolve()), "--worker"])
        catalog = dict(version=1, devices=dict.fromkeys(devices, 8192), plugins={"counter": plugin}, plans=[
            dict(id=d, model="counter", tasks=["compute"], compute=[d], plugin="counter", resident_mib={d:128},
                 work_mib={d:1}, session_mib={d:1}, step_ms=cost, max_sessions=2)
            for d, cost in zip(devices, (4, 10))])
        env = dict(os.environ, MUXRT_COOPERATIVE_YIELD="1", MUXRT_POLICY="interactive")
        def job(name, steps, **fields):
            return dict(id=name, model="counter", task="compute", trace=True, input=dict(steps=steps), **fields)

        with serve(root, catalog, env, binary=binary) as sock, ThreadPoolExecutor(2) as pool:
            pending = {}
            for d in devices:
                assert call(sock, job("warm-" + d, 1, plan=d))["ok"]["value"] == 1
                background = job("active-" + d, 8, plan=d, priority=8 if protected and d == "cpu:0" else 0)
                background["input"]["gate"] = d
                pending[d] = pool.submit(call, sock, background)
                wait_file(root / ("boundary-" + d), 15)
            with socket.socket(socket.AF_UNIX) as client:
                client.settimeout(12)
                client.connect(str(sock))
                client.sendall(json.dumps(dict(submit=job("urgent", 1, priority=4))).encode() + b"\n")
                with client.makefile() as src:
                    assert json.loads(src.readline())["accepted"]
                    (root / ("admitted-" + preferred)).touch()
                    try:
                        urgent = json.loads(src.readline())
                    finally:
                        for d in devices:
                            (root / ("admitted-" + d)).touch()
            replies = {d: f.result() for d, f in pending.items()}
            assert urgent["plan"] == preferred and urgent["ok"]["value"] == 1
            assert all(r["ok"]["value"] == 8 for r in replies.values())
            turns = {d:r["ok"]["turns"] for d,r in replies.items()}
            order = sorted((t["dispatch_us"], t["finish_us"], name) for name,r in
                           [("urgent", urgent), ("active", replies[preferred])] for t in r["trace"])
            return dict(preferred=preferred, protected_cpu=protected, urgent_plan=urgent["plan"],
                        widths=turns, selected_queue_order=[row[2] for row in order])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "current", "worker", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    results = {}
    for name in ("previous", "current"):
        rows = [run(getattr(args, name).resolve(), args.worker.absolute(), p) for p in (False, True)]
        for row in rows:
            winner = row["preferred"]
            widths = [1, 7] if name == "current" else [8]
            assert row["widths"][winner] == widths
            assert all(v == [8] for d,v in row["widths"].items() if d != winner)
            order = ["active", "urgent", "active"] if name == "current" else ["active", "urgent"]
            assert row["selected_queue_order"] == order
        results[name] = rows
    args.output.write_text(json.dumps(results, indent=2) + "\n")
