"""Exercise cold release routing after a device recovers and warm execution after store removal."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter_ns, sleep

from tests.integration.service import call
from tests.runtime.package_checkpoints import serve


def replay(binary, *, shards=0, samples=0):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        weights = root / "weights"
        weights.write_bytes(b"loaded release")
        digest = sha256(weights.read_bytes()).hexdigest()
        worker = root / "worker.py"
        worker.write_text("""import json, os, sys
from pathlib import Path
for line in sys.stdin:
    frame = json.loads(line)
    op = frame['op']
    if op == 'hello':
        result = dict(abi=1, stateless_infer=True)
    elif op == 'load':
        weight = Path(frame['plan']['options']['weight']).read_text()
        result = {}
    elif op == 'infer':
        result = dict(phase='done', output=[os.getpid(), weight, frame['request']['input']])
    else:
        result = {}
    print(json.dumps(dict(ok=result)), flush=True)
    if op == 'unload':
        break
""")
        queues = ["recovering", "healthy"]
        health = root / "health.json"

        def report(ready):
            health.write_text(json.dumps({"recovering": {"ready": ready}, "healthy": {"ready": True}}))

        report(False)
        plans = [
            dict(id=queue, model="example", tasks=["project"], plugin="worker", compute=[queue],
                 resident_mib={}, session_mib={}, work_mib={}, load_ms=delay, options=dict(weight="@release/weights"),
                 release={"weights": dict(source=source, sha256=sha256(b"absent").hexdigest()
                                          if queue == "recovering" else digest)})
            for queue, source, delay in (("recovering", "absent", 1), ("healthy", "weights", 50))
        ]
        for idx in range(shards):
            name = f"shard-{idx}"
            (root / name).write_text(name)
            plans[1]["release"][name] = dict(source=name, sha256=sha256(name.encode()).hexdigest())
        config = dict(
            version=1, plans=plans, live_probe=True, devices={"cpu:0": 64},
            compute_devices={key: dict(ready=True, provider="test", memory_domains=["cpu:0"])
                             for key in queues},
            compute_probes={"test": dict(queues=list(queues), command=dict(
                program="cat", args=[str(health)]))},
            plugins={"worker": dict(program=sys.executable, args=[str(worker)])},
        )
        cache = root / "cache"
        with serve(root, config, dict(os.environ, MUXRT_CACHE=str(cache)), binary=binary) as sock:
            deadline = monotonic() + 5
            while call(sock, {"resources": True})["compute_devices"]["recovering"]["probe_state"] != "unavailable":
                assert monotonic() < deadline, "device probe did not report loss"
                sleep(.02)
            report(True)
            while not call(sock, {"resources": True})["compute_devices"]["recovering"]["ready"]:
                assert monotonic() < deadline, "device probe did not recover"
                sleep(.02)
            job = dict(id="cold", model="example", task="project", input="hello")
            cold = call(sock, job)
            assert cold.get("plan") == "healthy" and cold["ok"][1:] == ["loaded release", "hello"], cold
            instances = call(sock, {"instances": True})["instances"]
            attempts = (instances["recovering"]["lifecycle"] or {}).get("artifacts")
            assert attempts is None, attempts
            assert instances["healthy"]["artifact_availability"] == "installed"
            installed, = [p.parent for p in cache.glob("*/weights")]
            def latencies():
                timings = []
                for idx in range(samples):
                    start = perf_counter_ns()
                    reply = call(sock, dict(job, id=f"measure-{idx}", plan="healthy"))
                    timings.append((perf_counter_ns() - start) / 1000)
                    assert reply["ok"] == cold["ok"], reply
                return timings

            present = latencies()
            installed.rename(root / "detached")
            warm = call(sock, dict(job, id="warm", plan="healthy"))
            assert warm["ok"] == cold["ok"], warm
            detached = latencies()
            snapshot = call(sock, {"instances": True})["instances"]["healthy"]
            assert snapshot["artifact_availability"] == "local", snapshot
            assert call(sock, {"stop_model": "healthy"})["state"] == "stopping"
            deadline = monotonic() + 5
            while call(sock, {"instances": True})["instances"]["healthy"]["state"] != "unloaded":
                assert monotonic() < deadline, "resident did not stop"
                sleep(.02)
            reloaded = call(sock, dict(job, id="reload", plan="healthy"))
            assert reloaded["ok"][1:] == cold["ok"][1:] and reloaded["ok"][0] != cold["ok"][0]
            assert installed.is_dir(), "new activation did not materialize its release"
            return dict(installed_us=present, detached_us=detached)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    replay(parser.parse_args().binary.resolve())
