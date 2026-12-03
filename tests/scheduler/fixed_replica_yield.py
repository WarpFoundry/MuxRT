"""Compare cooperative routing with one MiB below or exactly at the second CUDA grant."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory

from tests.integration.gpu_instance_isolation import wait_for_state
from tests.integration.service import call
from tests.runtime.delayed_worker_reply import wait_file
from tests.runtime.package_checkpoints import serve


def replay(binary, python, gpu, shortfall):
    grant = 1024
    capacity = 2 * grant - shortfall
    cpu = "cpu:0"
    worker = Path(__file__).with_name("replica_yield.py").resolve()
    catalog = {
        "version": 1,
        "devices": {cpu: 4096, gpu: capacity},
        "plugins": {"counter": {"program": str(python), "args": [str(worker), "--worker"]}},
        "plans": [],
    }
    for name, model, device in [("cpu", "counter", cpu), ("gpu", "counter", gpu), ("holder", "holder", gpu)]:
        plan = dict(id=name, model=model, plugin="counter", tasks=["compute"], compute=[device],
                    resident_mib={device: grant if device == gpu else 16}, session_mib={}, work_mib={}, max_sessions=2)
        if device == gpu:
            plan["fixed_memory"] = {"outside_pool_mib": 128}
        catalog["plans"].append(plan)
    env = dict(os.environ, MUXRT_COOPERATIVE_YIELD="1", MUXRT_POLICY="interactive",
               PYTORCH_CUDA_ALLOC_CONF="backend:cudaMallocAsync")

    def job(name, steps=1, **fields):
        return dict(id=name, task="compute", model="counter", input={"steps": steps}, trace=True) | fields

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        with serve(root, catalog, env, binary=binary) as sock, ThreadPoolExecutor(1) as pool:
            holder = call(sock, job("warm-holder", model="holder"))
            assert holder.get("ok", {}).get("value") == 1, holder
            background = job("background", 8, plan="cpu")
            background["input"]["gate"] = True
            active = pool.submit(call, sock, background)
            wait_file(root / "boundary", 20)
            with socket.socket(socket.AF_UNIX) as client:
                client.settimeout(30)
                client.connect(str(sock))
                client.sendall(json.dumps({"submit": job("urgent", priority=4)}).encode() + b"\n")
                with client.makefile() as stream:
                    assert json.loads(stream.readline())["accepted"]
                    if shortfall:
                        (root / "admitted").touch()
                    try:
                        foreground = json.loads(stream.readline())
                    finally:
                        (root / "admitted").touch()
            background = active.result()
            assert foreground.get("ok", {}).get("value") == 1 and background["ok"]["value"] == 8, foreground
            assert foreground["plan"] == ("cpu" if shortfall else "gpu"), foreground
            instances = call(sock, {"instances": True})["instances"]
            loaded = {}
            for name in ("gpu", "holder"):
                report = instances[name].get("load_report") or {}
                if fixed := report.get("fixed_memory"):
                    assert fixed["reserved_mib"][gpu] == grant
                    receipt = fixed["receipt"]
                    assert receipt["backed_bytes"] > 0 and receipt["boundary"]["sample"] == 1
                    loaded[name] = dict(reserved_mib=grant, backed_bytes=receipt["backed_bytes"])
            assert set(loaded) == ({"holder"} if shortfall else {"holder", "gpu"}), loaded
            for name in loaded:
                call(sock, {"stop_model": name})
                wait_for_state(sock, name, lambda row: row["state"] == "unloaded")
            return dict(capacity_mib=capacity, gpu_grants=loaded, foreground_plan=foreground["plan"],
                        background_turns=background["ok"]["turns"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "current", "worker", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--gpu", required=True, help="Physical cuda:GPU-... domain")
    args = cli.parse_args()
    results = {}
    for label in ("previous", "current"):
        rows = [replay(getattr(args, label).resolve(), args.worker.absolute(), args.gpu, n) for n in (1, 0)]
        assert rows[0]["background_turns"] == ([1, 7] if label == "current" else [8]), rows
        assert rows[1]["background_turns"] == [8], rows
        results[label] = rows
    args.output.write_text(json.dumps(results, indent=2) + "\n")
