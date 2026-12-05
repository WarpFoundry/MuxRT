"""Time successive partial outputs on one live public-service stream."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns


def worker():
    partial = None
    finished = False
    for line in sys.stdin:
        request = json.loads(line)
        op = request["op"]
        reply = {}
        if op == "hello":
            reply = {"abi": 1, "bounded_snapshot_staging": True}
        elif op == "load":
            reply = dict(snapshot_group="test", snapshot_protocol="test-v1",
                         host_checkpoint="directory-v1", verified_input_snapshot=True)
        elif op == "open":
            n = request["request"]["input"]
            partial = json.dumps({"ok": {"phase": "listen", "input_boundary": {"update": list(range(n))}}},
                                 separators=(",", ":"))
            finished = False
            sequence = 0
        elif op == "input":
            sequence += 1
            finished = request["chunk"]["end"]
        elif op == "export":
            assert request["expected_boundary"] == {"next_sequence": sequence, "partial": list(range(n))}
            (Path(request["directory"]) / "cursor").write_bytes(bytes([sequence]))
        elif op == "tick":
            if not finished:
                print(partial, flush=True)
                continue
            reply = {"phase": "listen", "output": True}
        print(json.dumps({"ok": reply}), flush=True)
        if op == "unload":
            return


def measure(binary, checkpoint=False):
    from tests.integration.service import call
    from tests.runtime.package_checkpoints import measured_service

    host_mib = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                        if line.startswith("MemTotal:"))) // 1024
    catalog = dict(version=1, devices={"cpu:0": host_mib}, plugins={"replay": dict(
        program=sys.executable, args=[str(Path(__file__).resolve()), "--worker"])},
        plans=[dict(id="test", model="test", tasks=["listen"], compute=["cpu:0"], plugin="replay",
                    resident_mib={"cpu:0": 1}, session_mib={}, work_mib={})])
    samples = {}
    with TemporaryDirectory() as temp:
        with measured_service(Path(temp), catalog, dict(os.environ), binary=binary.resolve()) as (socket, digest):
            for size in (16, 4096, 65536):
                expected = list(range(size))
                ident = str(size)
                job = dict(id=ident, task="listen", input=size)
                if checkpoint:
                    job["stream_checkpoint_bytes"] = 1 << 20
                opened = call(socket, job)
                assert opened.get("next_sequence") == 0 and opened["partial"] == expected, opened
                times = []
                for seq in range(28):
                    append = dict(append_input=ident, chunk=dict(sequence=seq, data=None, end=False))
                    start = perf_counter_ns()
                    response = call(socket, append)
                    elapsed = (perf_counter_ns() - start) / 1000
                    assert response["partial"] == expected and response["next_sequence"] == seq + 1
                    if checkpoint:
                        assert response["checkpoint"]["saved"], response["checkpoint"]
                    if seq >= 4:
                        times.append(elapsed)
                assert call(socket, dict(append_input=ident, chunk=dict(sequence=28, data=None, end=True)))["ok"] is True
                samples[ident] = times
            for allowance, saved in [(1 << 20, True), (1, False)]:
                ident = f"protected-{allowance}"
                reply = call(socket, dict(id=ident, task="listen", input=4096, stream_checkpoint_bytes=allowance))
                for seq in range(2):
                    assert reply["next_sequence"] == seq and reply["partial"] == list(range(4096))
                    assert reply["checkpoint"]["saved"] is saved, reply["checkpoint"]
                    reply = call(socket, dict(append_input=ident, chunk=dict(sequence=seq, data=None, end=seq == 1)))
                assert reply["ok"] is True
    return dict(binary_sha256=digest, latency_us=samples)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for name in ("control", "candidate", "output"):
            parser.add_argument(name, type=Path)
        parser.add_argument("--checkpoint", action="store_true", help="capture each timed boundary")
        args = parser.parse_args()
        rows = [dict(arm=arm, **measure(getattr(args, arm), args.checkpoint)) for arm in
                ("control", "candidate", "candidate", "control", "candidate", "control", "control", "candidate")]
        args.output.write_text(json.dumps(rows) + "\n")
