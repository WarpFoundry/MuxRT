"""A prepared-release receipt wakes a cooperative peer on its occupied queue."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep

from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import measured_service


WORKER = """
from pathlib import Path
from time import monotonic, sleep
from runtime.cooperation import yield_requested

class Worker:
    def __init__(self, plan):
        self.options = plan["options"]

    def open(self, task, data):
        return {"first": True}

    def step(self, state):
        if "weights" in self.options:
            return {"phase": "infer", "output": int(Path(self.options["weights"]).read_text())}
        if not state["first"]:
            return {"phase": "finished", "output": 2}
        deadline = monotonic() + 10
        Path("active").touch()
        while not Path("inspect").is_file() and monotonic() < deadline:
            sleep(.001)
        Path("sample").write_text(str(yield_requested()))
        Path("sample").replace("initial-hint")
        while not yield_requested() and not Path("resume").exists() and monotonic() < deadline:
            sleep(.001)
        notified = yield_requested()
        if not notified and not Path("resume").exists():
            raise RuntimeError("prepared release did not notify active worker")
        state["first"] = False
        return {"phase": "yielded" if notified else "progress", "work": {"unit": "blocks", "count": 1}}

load = Worker
"""


def wait_file(path):
    until = monotonic() + 5
    while not path.exists():
        if monotonic() > until:
            raise TimeoutError(str(path))
        sleep(.002)


def trial(binary, valid_release):
    fetching, publish = Event(), Event()
    data = b"42"

    class Registry(BaseHTTPRequestHandler):
        def do_GET(self):
            fetching.set()
            if not publish.wait(12):
                self.send_error(504)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    with TemporaryDirectory() as directory, ThreadingHTTPServer(("127.0.0.1", 0), Registry) as registry:
        root = Path(directory)
        worker = root / "worker.py"
        worker.write_text(WORKER)
        Thread(target=registry.serve_forever, daemon=True).start()
        try:
            plan = {"compute": ["processor"], "tasks": ["infer"], "plugin": "w",
                    "resident_mib": {"processor": 1}, "session_mib": {}, "work_mib": {}}
            release = {"weights": {"source": f"http://127.0.0.1:{registry.server_port}/weights",
                                   "sha256": sha256(data if valid_release else b"another release").hexdigest()}}
            cat = {"version": 1, "devices": {"processor": 64},
                   "plugins": {"w": {"program": sys.executable, "args": [str(ROOT / "src/platform/python/runtime/task_worker.py"), str(worker)]}},
                   "plans": [dict(plan, model="hot", id="hot", options={}),
                             dict(plan, model="cold", id="cold", release=release, options={"weights": "@release/weights"})]}
            env = dict(os.environ, MUXRT_COOPERATIVE_YIELD="1", MUXRT_CACHE=str(root / "cache"),
                       PYTHONPATH=os.pathsep.join([str(ROOT / "src/platform/python"), str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
            with measured_service(root, cat, env, binary=binary) as (sock, digest), ThreadPoolExecutor(2) as clients:
                subprocess.run([binary, "start", sock, "hot"], check=True, stdout=subprocess.DEVNULL)
                active = clients.submit(call, sock, dict(id="background", plan="hot", task="infer", trace=True))
                wait_file(root / "active")
                urgent = clients.submit(call, sock, dict(id="urgent", plan="cold", priority=8, task="infer", trace=True))
                assert fetching.wait(5), "missing release transfer"
                (root / "inspect").touch()
                wait_file(root / "initial-hint")
                initial_hint = (root / "initial-hint").read_text()
                publish.set()
                foreground = urgent.result()
                if not valid_release:
                    (root / "resume").touch()
                background = active.result()
                assert initial_hint == "False", initial_hint
                assert background.get("ok") == 2, background
                if not valid_release:
                    assert "digest mismatch" in foreground.get("error", ""), foreground
                    assert background["trace"][0]["phase"] == "progress", background
                    return dict(controller_sha256=digest, hint_during_transfer=False, foreground=foreground,
                                background=background)
                assert foreground.get("ok") == 42, foreground
                first, last = background["trace"]
                turn, = foreground["trace"]
                assert first["phase"] == "yielded" and first["finish_us"] <= turn["dispatch_us"]
                assert turn["finish_us"] <= last["dispatch_us"], (turn, last)
                return dict(controller_sha256=digest, hint_during_transfer=False, foreground=foreground,
                            background=background)
        finally:
            publish.set()
            registry.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipts = {name: trial(args.binary.resolve(), valid) for name, valid in (("installed", True), ("rejected", False))}
    args.output.write_text(json.dumps(receipts, indent=2) + "\n")
