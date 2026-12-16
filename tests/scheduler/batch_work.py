"""Exercise per-row work limits through a package, worker and running scheduler."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT


MODEL = """
from pathlib import Path
import time

class Reader:
    def open(self, task, data):
        return data

    def step(self, state):
        if state.get("ready"):
            return self.finish([state])
        state["ready"] = True
        if "gate" in state:
            gate = Path(state["gate"])
            gate.with_suffix(".entered").touch()
            while not gate.exists():
                time.sleep(.005)
        return dict(phase="prepare", batch_key="readings",
                    telemetry={"next_batch_work":{"units":state["units"], state["ceiling"]:6}})

    def finish(self, states):
        return dict(phase="read", output={"rows":[s["units"] for s in states]})

    def step_batch(self, states):
        return [{"ok":self.finish(states)} for _ in states]

def load_model(context):
    return Reader()
"""


def trial(root, ceiling, lengths, expected):
    package = root / "reader"
    package.mkdir()
    target = dict(resident_mib={"cpu:0": 1}, session_mib={}, work_mib={},
                  max_sessions=3, step_batch={"read": 3})
    spec = dict(abi=1, model="reader", tasks=["read"], files=[], targets={"linux-host": target})
    (package / "muxrt_model.py").write_text("MUXRT_MODEL = " + repr(spec) + "\n" + MODEL)
    cat = json.loads(subprocess.check_output([
        sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", package,
        "--device", "cpu:0", "--legacy-elastic",
    ]))
    gate = root / "release"
    with serve(root, cat, dict(os.environ, MUXRT_CACHE=str(root / "cache"))) as sock, ExitStack() as stack:
        replies = []
        try:
            # Hold the first step until every request has a queue ticket.
            for units in lengths:
                data = {"units": units, "ceiling": ceiling}
                if not replies:
                    data["gate"] = str(gate)
                job = dict(id=f"row-{units}", task="read", input=data)
                client = stack.enter_context(socket.socket(socket.AF_UNIX))
                client.settimeout(10)
                client.connect(str(sock))
                client.sendall((json.dumps({"submit": job}) + "\n").encode())
                stream = stack.enter_context(client.makefile())
                assert json.loads(stream.readline())["accepted"]
                replies.append(stream)
                if len(replies) == 1:
                    until = time.monotonic() + 5
                    while not gate.with_suffix(".entered").exists():
                        assert time.monotonic() < until, "first step did not start"
                        time.sleep(.005)
        finally:
            gate.touch()
        answers = [json.loads(stream.readline()) for stream in replies]
        assert [a["ok"]["rows"] for a in answers] == expected, answers


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        trial(Path(tmp), "limit", (4, 5, 2), [[4, 2], [5], [4, 2]])
    with tempfile.TemporaryDirectory() as tmp:
        trial(Path(tmp), "limit", (2, 4, 1), [[2, 4], [2, 4], [1]])
    with tempfile.TemporaryDirectory() as tmp:
        trial(Path(tmp), "padded_limit", (2, 4, 1), [[2, 1], [4], [2, 1]])
