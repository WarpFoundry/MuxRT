"""Measure work ended at a live cancellation boundary in a warmed CUDA worker."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from tests.integration.service import call
from tests.runtime.delayed_worker_reply import wait_file
from tests.runtime.package_checkpoints import serve


def run(binary, worker):
    device = "cuda:0"
    plan = dict(id="worker", model="counter", tasks=["compute"], compute=[device], plugin="counter",
                resident_mib={device: 128}, session_mib={device: 1}, work_mib={device: 1}, max_sessions=2)
    plugin = dict(program=str(worker), args=[str(Path(__file__).with_name("replica_yield.py").resolve()), "--worker"])
    catalog = dict(version=1, devices={device: 2048}, plugins={"counter": plugin}, plans=[plan])
    env = dict(os.environ, MUXRT_COOPERATIVE_YIELD="1", MUXRT_POLICY="interactive")
    def job(ident, **fields):
        return dict(id=ident, model="counter", task="compute", input={"steps": 1}) | fields

    results = {}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        with serve(root, catalog, env, binary=binary) as sock, ThreadPoolExecutor(1) as pool:
            assert call(sock, job("warm"))["ok"]["value"] == 1
            for mode in ("cancel", "deadline", "idle-peer"):
                if mode == "idle-peer":
                    assert call(sock, job("held", input={"hold": True}))["await_input"]
                request = job(mode, input=dict(steps=8, gate=mode, record_turn=True))
                if mode == "deadline":
                    request["deadline_ms"] = 500
                active = pool.submit(call, sock, request)
                wait_file(root / ("boundary-" + mode), 10)
                if mode == "deadline":
                    sleep(.6)
                else:
                    assert call(sock, {"cancel": "held" if mode == "idle-peer" else mode})["cancel_requested"]
                assert not active.done()
                owners = call(sock, {"resources": True})["owners"]
                assert any(o["kind"] == "session" and o["request"] == mode for o in owners)
                (root / ("admitted-" + mode)).touch()
                response = active.result()
                if mode == "idle-peer":
                    assert response["ok"]["value"] == 8
                elif mode == "deadline":
                    assert "deadline" in response["error"], response
                else:
                    assert response["error"] == "cancelled", response
                count = int((root / "completed-turn").read_text())
                (root / "completed-turn").unlink()
                assert call(sock, job("after-" + mode))["ok"]["value"] == 1
                assert not any(o["kind"] == "session" for o in call(sock, {"resources": True})["owners"])
                results[mode] = count
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "current", "worker", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    rows = {name: run(getattr(args, name).resolve(), args.worker.absolute()) for name in ("previous", "current")}
    assert rows["previous"] == dict(cancel=8, deadline=8, **{"idle-peer": 8}), rows
    assert rows["current"] == dict(cancel=1, deadline=1, **{"idle-peer": 8}), rows
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
