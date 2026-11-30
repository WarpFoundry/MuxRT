"""Hold back one remote release while submitting work to a resident on the same queue."""

import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from copy import deepcopy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
from threading import Event, Thread
import time

from tests.integration.concurrent_install import inputs, LINEAR
from tests.runtime.package_checkpoints import serve
from tests.integration.service import ROOT, call


def trial(root, fixture, limit, binary, *, baseline=False, cancel=False):
    catalog, job, blob, oracle = inputs(fixture)
    (cold,) = catalog["plans"]
    hot = deepcopy(cold)
    name = "blob" if fixture else "weights"
    hot["options"][name] = str(
        (fixture / "mnist.blob") if fixture else LINEAR / "weights.json"
    )
    hot["id"] = "resident"
    catalog["plans"].append(hot)
    catalog["devices"]["cpu:0"] = sum(
        cold[field]["cpu:0"] for field in ("resident_mib", "session_mib", "work_mib")
    )
    if limit == "both":
        catalog["devices"]["cpu:0"] += hot["resident_mib"]["cpu:0"]
    gate, fetching = Event(), Event()
    requests = []

    class Origin(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            fetching.set()
            if gate.wait(12):
                self.wfile.write(blob)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Origin) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            cold["release"] = {
                "model": dict(
                    source=f"http://127.0.0.1:{server.server_port}/model",
                    sha256=hashlib.sha256(blob).hexdigest(),
                )
            }
            with (
                serve(
                    root,
                    catalog,
                    dict(os.environ, MUXRT_CACHE=str(root / "cache")),
                    binary=binary,
                ) as sock,
                ThreadPoolExecutor(3) as pool,
            ):

                def run(ident, plan, **kwargs):
                    return call(
                        sock,
                        dict(job, id=ident, plan=plan["id"], trace=True, **kwargs),
                        timeout=8,
                    )

                control = run("control", hot)
                if oracle:
                    ((key, expected),) = oracle.items()
                    assert all(
                        abs(x - y) <= 0.1 + 0.02 * abs(y)
                        for x, y in zip(
                            control["ok"]["tensors"][key]["values"],
                            expected["values"],
                            strict=True,
                        )
                    )
                else:
                    assert control["ok"] == {"vectors": [[1, 0], [0, 1]]}
                incoming = pool.submit(run, "incoming", cold)
                try:
                    assert fetching.wait(4)
                    owners = call(sock, {"resources": True})["owners"]
                    states = call(sock, {"instances": True})["instances"]
                    hot_job = pool.submit(run, "short", hot)
                    if baseline:
                        try:
                            hot_job.result(timeout=0.3)
                        except TimeoutError:
                            pass
                        else:
                            raise AssertionError(
                                "old service advanced the resident while acquiring the release"
                            )
                        assert any(o["plan"] == cold["id"] for o in owners)
                    else:
                        short = hot_job.result(timeout=3)
                        assert short["ok"] == control["ok"]
                        assert [(o["plan"], o["kind"]) for o in owners] == [
                            (hot["id"], "resident")
                        ]
                        assert states[cold["id"]]["state"] == "installing"
                        if oracle:
                            first, again = [
                                r["trace"][0]["resources"] for r in (control, short)
                            ]
                            assert (
                                again["completed_submissions"]
                                == first["completed_submissions"] + 1
                                and again["worker_pid"] == first["worker_pid"]
                            )
                        auto = call(
                            sock,
                            dict(job, id="automatic", model=hot["model"], trace=True),
                            timeout=3,
                        )
                        assert auto["plan"] == hot["id"] and auto["ok"] == control["ok"]
                        if cancel:
                            assert call(sock, {"cancel": "incoming"})[
                                "cancel_requested"
                            ]
                            assert (
                                incoming.result(timeout=3)["error_kind"] == "cancelled"
                            )
                            expired = run("expire", cold, deadline_ms=80)
                            assert (
                                expired["error_kind"] == "deadline"
                                and expired["first_dispatch_ms"] is None
                            ), expired
                            assert run("incoming", hot)["ok"] == control["ok"]
                finally:
                    gate.set()
                assert hot_job.result(timeout=5)["ok"] == control["ok"]
                if cancel:
                    end = time.monotonic() + 4
                    while True:
                        row = call(sock, {"instances": True})["instances"][cold["id"]]
                        if row["state"] != "installing":
                            break
                        assert time.monotonic() < end
                    assert row["state"] == "unloaded" and row["load_report"] is None, (
                        row
                    )
                    result = run("late", cold)
                else:
                    result = incoming.result(timeout=8)
                assert requests == ["/model"] and result["ok"] == control["ok"], result
                return dict(
                    host_budget_mib=catalog["devices"]["cpu:0"],
                    device=hot["compute"][0],
                    cold_state_during_get=states[cold["id"]]["state"],
                    owners_during_get=[(o["plan"], o["kind"]) for o in owners],
                    resident_finished_before_release=not baseline,
                    cancel_and_deadline_checked=cancel,
                    auto_routed_during_install=auto["plan"] if not baseline else None,
                    http_gets=len(requests),
                    scores_match=True,
                )
        finally:
            gate.set()
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mnist", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    record = {}
    fixture = args.mnist.resolve() if args.mnist else None
    for limit in ["both", "one"]:
        for old in [True, False] if args.baseline else [False]:
            binary = args.baseline.resolve() if old else ROOT / "target/release/muxrt"
            with tempfile.TemporaryDirectory() as tmp:
                record[("old-" if old else "new-") + limit] = trial(
                    Path(tmp),
                    fixture,
                    limit,
                    binary,
                    baseline=old,
                    cancel=not old and limit == "one",
                )
    args.output.write_text(json.dumps(record, indent=2) + "\n")
