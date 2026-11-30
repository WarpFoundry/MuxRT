"""Route cold requests using an SDK-populated store, including a new release over cached objects."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
from threading import Event, Thread

from tests.integration.concurrent_install import CURRENT, inputs
from tests.runtime.package_checkpoints import serve
from tests.integration.service import call


def replay(root, fixture, binary, scenario, old=False):
    catalog, request, blob, oracle = inputs(fixture)
    (cloud,) = catalog["plans"]
    local = deepcopy(cloud)
    cloud.update(id="cloud", load_ms=1, step_ms=1)
    local.update(id="local", load_ms=80, step_ms=10)
    catalog["plans"].append(local)
    requests = Counter()
    started, release = Event(), Event()
    extra = b"cloud plan configuration"

    class Origin(BaseHTTPRequestHandler):
        def do_GET(self):
            requests[self.path] += 1
            data = extra if self.path == "/extra" else blob
            if self.path == "/extra":
                started.set()
                if scenario == "offline":
                    self.send_error(503)
                    return
                if scenario in ("inflight", "late-seed") and not release.wait(12):
                    return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Origin) as server:

        def item(name, data):
            return dict(
                source=f"http://127.0.0.1:{server.server_port}/{name}",
                sha256=hashlib.sha256(data).hexdigest(),
            )

        local["release"] = {"model": item("mirror", blob)}
        cloud["release"] = {
            "model": item("primary", blob),
            "extra": item("extra", extra),
        }
        if scenario in ("short-fetch", "long-fetch"):
            cloud["fetch_ms"] = 2 if scenario == "short-fetch" else 200
        thread = Thread(target=server.serve_forever)
        thread.start()
        env = dict(
            os.environ, MUXRT_CACHE=str(root / "cache"), MUXRT_POLICY="interactive"
        )
        try:
            with (
                serve(root, catalog, env, binary=binary) as sock,
                ThreadPoolExecutor(1) as pool,
                ExitStack() as stack,
            ):

                def availability():
                    rows = call(sock, {"instances": True})["instances"]
                    return {
                        name: row["artifact_availability"] for name, row in rows.items()
                    }

                if not old:
                    assert availability() == {"local": "download", "cloud": "download"}
                    assert not requests and not (root / "cache").exists()
                job = dict(request, id="auto", model=local["model"], trace=True)
                if scenario == "late-seed":
                    pinned = pool.submit(
                        call, sock, dict(request, id="pinned", plan="cloud")
                    )
                    assert started.wait(4)
                    client = stack.enter_context(socket.socket(socket.AF_UNIX))
                    client.settimeout(4)
                    client.connect(str(sock))
                    client.sendall((json.dumps({"submit": job}) + "\n").encode())
                    stream = stack.enter_context(client.makefile())
                    assert json.loads(stream.readline())["accepted"]
                seed = deepcopy(catalog)
                if scenario != "published":
                    seed["plans"][1]["release"]["model"] = item("seed", blob)
                path = root / "seed.json"
                path.write_text(json.dumps(seed))
                reference = json.loads(
                    subprocess.check_output(
                        [CURRENT / "examples/stream_input", path, local["id"]],
                        text=True,
                        env=env,
                        input=json.dumps(dict(request, id="seed")) + "\n",
                        timeout=20,
                    )
                )["ok"]
                if oracle:
                    ((key, target),) = oracle.items()
                    assert all(
                        abs(x - y) <= 0.1 + 0.02 * abs(y)
                        for x, y in zip(
                            reference["tensors"][key]["values"],
                            target["values"],
                            strict=True,
                        )
                    )
                else:
                    assert reference == {"vectors": [[1, 0], [0, 1]]}
                before = requests.copy()
                if not old and scenario != "late-seed":
                    expected_local = "installed" if scenario == "published" else "local"
                    assert availability() == {
                        "local": expected_local,
                        "cloud": "download",
                    }
                device = local["compute"][0]
                counter = (
                    Path("/sys/bus/pci/devices")
                    / device.split(":", 1)[-1]
                    / "npu_busy_time_us"
                )
                busy = int(counter.read_text()) if oracle else None
                if scenario == "inflight":
                    pinned = pool.submit(
                        call, sock, dict(request, id="pinned", plan="cloud")
                    )
                    assert started.wait(4)
                try:
                    output = (
                        json.loads(stream.readline())
                        if scenario == "late-seed"
                        else call(sock, job, timeout=4)
                    )
                    busy_delta = int(counter.read_text()) - busy if oracle else None
                    submissions = (
                        output["trace"][0]["resources"]["completed_submissions"]
                        if oracle
                        else None
                    )
                    if oracle:
                        assert busy_delta > 0 and submissions > 0
                    new_gets = dict(requests - before)
                finally:
                    release.set()
                assert output["ok"] == reference, output
                expected = "cloud" if old or scenario == "short-fetch" else "local"
                assert output["plan"] == expected, (output["plan"], expected)
                if scenario in ("inflight", "late-seed"):
                    assert pinned.result(timeout=5)["plan"] == "cloud"
                else:
                    assert new_gets == ({"/extra": 1} if expected == "cloud" else {}), (
                        new_gets
                    )
                    forced = call(sock, dict(request, id="pinned", plan="cloud"))
                    if scenario == "offline":
                        assert (
                            forced["error_kind"] == "artifact_failure"
                            and requests["/extra"] > 0
                        ), forced
                    else:
                        assert forced["plan"] == "cloud" and forced["ok"] == reference
                return dict(
                    selected=output["plan"],
                    requests_since_seed=new_gets,
                    pinned_plan="cloud",
                    pinned_outcome="artifact_failure"
                    if scenario == "offline"
                    else "ok",
                    matches_sdk=True,
                    device=device,
                    **(
                        dict(
                            npu_busy_delta_us=busy_delta, graph_submissions=submissions
                        )
                        if oracle
                        else {}
                    ),
                )
        finally:
            release.set()
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--mnist", type=Path)
    cli.add_argument("--baseline", type=Path)
    cli.add_argument("--only-baseline", action="store_true")
    args = cli.parse_args()
    result = {}
    for case in (["before"] if args.baseline else []) + (
        []
        if args.only_baseline
        else [
            "published",
            "object-cache",
            "short-fetch",
            "long-fetch",
            "inflight",
            "late-seed",
            "offline",
        ]
    ):
        old = case == "before"
        with tempfile.TemporaryDirectory() as tmp:
            result[case] = replay(
                Path(tmp),
                args.mnist,
                args.baseline.resolve() if old else CURRENT / "muxrt",
                case,
                old,
            )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
