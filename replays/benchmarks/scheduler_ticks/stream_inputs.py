"""Compare ordered input delivery through the public socket and an ABI 1 worker."""

from contextlib import contextmanager, nullcontext
import argparse
import base64
import json
import os
import socket
from pathlib import Path
import sys
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import zlib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tests.harness.service import call
from tests.harness.package_checkpoints import serve


def checksum(data):
    if isinstance(data, str):
        return zlib.crc32(base64.b64decode(data, validate=True))
    return sum(data)


class Stream:
    def __init__(self):
        self.check = 0
        self.end = False

    def append(self, chunk):
        self.check = checksum(chunk["data"])
        self.end = chunk["end"]


class Receiver:
    def open(self, task, data):
        return Stream()

    def step(self, session):
        receipt = {"checksum": session.check}
        if session.end:
            return {"phase": "receive", "output": receipt}
        return {"phase": "receive", "input_boundary": {"update": receipt}}


@contextmanager
def waiting_peer(sock, ident):
    with socket.socket(socket.AF_UNIX) as pending:
        pending.settimeout(60)
        pending.connect(str(sock))
        job = dict(model="peer", task="receive", input={}, id=ident, priority=5, deadline_ms=60_000)
        pending.sendall((json.dumps(dict(submit=job)) + "\n").encode())
        with pending.makefile() as replies:
            assert json.loads(replies.readline())["accepted"]
            yield
            assert json.loads(replies.readline())["await_input"]
    result = call(sock, dict(append_input=ident, chunk=dict(sequence=0, data=[1], end=True)))
    assert result["ok"] == {"checksum": 1}, result


def replay(binary, repeats, client=None, *, separate=False, contested=False):
    cases = {"pcm_64k": base64.b64encode(bytes(range(256)) * 250).decode(),
             "array_16": list(range(16)), "array_8192": list(range(8192)),
             "array_65536": list(range(65536))}
    plan = dict(id="cpu", model="receiver", tasks=["receive"], compute=["cpu:0"], plugin="receiver",
                resident_mib={"cpu:0": 16}, work_mib={}, session_mib={})
    args = [str(Path(__file__).resolve()), "--worker"]
    if separate:
        args.append("--separate")
    config = dict(version=1, devices={"cpu:0": 16384}, plans=[plan], plugins={"receiver": dict(
        program=sys.executable, args=args)})
    env = dict(os.environ)
    if contested:
        domain = "contested-memory"
        plan.update(compute=[domain], resident_mib={domain: 1})
        config.update(devices={domain: 1}, step_slice_ms=42, live_probe=False,
                      plans=[plan, dict(plan, id="peer", model="peer", step_ms=30)])
        env["MUXRT_POLICY"] = "interactive"
    with TemporaryDirectory() as temp, serve(Path(temp), config, env, binary=binary) as sock:
        result = {}
        for case, data in cases.items():
            if client is not None:
                command = dict(id=case, data=data, expected=checksum(data), repeats=repeats)
                result[case] = json.loads(subprocess.check_output([client, sock], input=json.dumps(command).encode()))
                continue
            opened = call(sock, dict(id=case, model="receiver", task="receive", input={}))
            assert opened.get("await_input"), opened
            expected = checksum(data)
            rows = []
            with waiting_peer(sock, case + "-peer") if contested else nullcontext():
                for seq in range(8 + repeats):
                    end = seq == 7 + repeats
                    command = dict(append_input=case, chunk=dict(sequence=seq, end=end, data=data))
                    begin = perf_counter_ns()
                    answer = call(sock, command)
                    elapsed_us = (perf_counter_ns() - begin) / 1000
                    assert answer.get("ok" if end else "partial") == {"checksum": expected}, answer
                    assert end or answer["next_sequence"] == seq + 1
                    if seq >= 8:
                        rows.append(elapsed_us)
            result[case] = rows
    return result


if __name__ == "__main__":
    if sys.argv[1:] in (["--worker"], ["--worker", "--separate"]):
        sys.path[:0] = [str(ROOT / "src/platform/python"), str(ROOT / "src")]
        from runtime.task_worker import serve as worker
        receiver = Receiver()
        receiver.input_tick = "--separate" not in sys.argv[2:]
        worker(lambda plan: receiver)
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for key in ("control", "candidate", "output"):
            parser.add_argument(key, type=Path)
        parser.add_argument("--repeats", type=int, default=40)
        parser.add_argument("--clients", nargs=2, type=Path, metavar=("CONTROL", "CANDIDATE"))
        parser.add_argument("--contested", action="store_true", help="queue a timed peer throughout each public-socket stream")
        parser.add_argument("--control-separate", action="store_true",
                            help="use a runner that opts out of combined input on the control arm")
        parser.add_argument("--candidate-first", action="store_true",
                            help="reverse the four treatment assignments")
        args = parser.parse_args()
        if args.contested and args.clients:
            parser.error("--contested requires the public socket client")
        records = []
        first, second = ("candidate", "control") if args.candidate_first else ("control", "candidate")
        for arm in (first, second, second, first):
            client = args.clients[arm == "candidate"].resolve() if args.clients else None
            samples = replay(getattr(args, arm).resolve(), args.repeats, client,
                             separate=args.control_separate and arm == "control", contested=args.contested)
            records.append(dict(arm=arm, samples_us=samples))
        args.output.write_text(json.dumps(records) + "\n")
