"""Compare time to a queryable staged catalog without starting model workers."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns, sleep


def start(binary, catalog, endpoint, expected):
    with subprocess.Popen([binary, "serve", catalog, endpoint]) as process:
        try:
            with socket.socket(socket.AF_UNIX) as client:
                deadline = perf_counter_ns() + 30_000_000_000
                while True:
                    try:
                        client.connect(str(endpoint))
                        break
                    except (FileNotFoundError, ConnectionRefusedError):
                        if process.poll() is not None or perf_counter_ns() >= deadline:
                            raise RuntimeError("service failed to publish the endpoint")
                        sleep(0.0001)
                client.settimeout(10)
                connected = perf_counter_ns()
                client.sendall(b'{"models":true}\n')
                with client.makefile("rb") as stream:
                    reply = json.loads(stream.readline())
                queried = perf_counter_ns()
                assert {p: (row["revision"], row["stage_bindings"]) for p, row in reply["plans"].items()} == expected
                return connected, queried
        finally:
            process.terminate()
            process.wait()
            endpoint.unlink(missing_ok=True)


def replay(source, binaries, sizes):
    template = json.loads(source.read_bytes())
    plan, = template["plans"]
    selected = {stage: {k: slot["provider"] for k, slot in slots.items() if slot.get("provider")}
                for stage, slots in plan["stage_composition"]["stages"].items()}
    selected = {stage: slots for stage, slots in selected.items() if slots}
    rows = []
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        catalog, endpoint = root / "catalog.json", root / "service.sock"
        for size in sizes:
            fixture = deepcopy(template)
            fixture.update(live_probe=False, prewarm=[], plans=[dict(plan, id=f"replica-{i}") for i in range(size)])
            catalog.write_text(json.dumps(fixture))
            expected = {p["id"]: (plan["options"]["revision"], selected) for p in fixture["plans"]}
            for arm in ("control", "candidate", "candidate", "control",
                        "candidate", "control", "control", "candidate") * 3:
                began = perf_counter_ns()
                connected, queried = start(binaries[arm], catalog, endpoint, expected)
                rows.append(dict(plans=size, arm=arm, connected_ms=(connected-began)/1e6,
                                 queried_ms=(queried-began)/1e6))
    return dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                service_sha256={k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in binaries.items()},
                samples=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "control", "candidate", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = replay(args.source, dict(control=args.control.resolve(), candidate=args.candidate.resolve()), (1, 16, 64))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
