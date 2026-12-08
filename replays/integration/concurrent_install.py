"""Replay cold SDK and service installations against the same local content store."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event, Thread
import time

from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call, comparison_env

LINEAR = ROOT / "tests/fixtures/linear"
CURRENT = ROOT / "target/release"


def inputs(fixture):
    if fixture:
        from tests.harness.intel_npu import tensor

        catalog = json.loads(
            subprocess.check_output(
                [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", fixture]
            )
        )
        (plan,) = catalog["plans"]
        image = tensor(fixture / "test_data_set_0/input_0.pb")
        scores = tensor(fixture / "test_data_set_0/output_0.pb")
        plan["options"]["blob"] = "@release/model"
        return (
            catalog,
            dict(input=dict(tensors=image), task=plan["tasks"][0]),
            (fixture / "mnist.blob").read_bytes(),
            scores,
        )
    catalog = json.loads((LINEAR / "catalog.json").read_text())
    catalog["plugins"]["projector"]["args"] = [str(LINEAR / "worker.py")]
    catalog["plans"][0]["options"]["weights"] = "@release/model"
    data = (LINEAR / "weights.json").read_bytes() + b" " * (256 << 10)
    return catalog, json.loads((LINEAR / "requests.jsonl").read_text()), data, None


def trial(root, spec, mode, sdk, engine, baseline=False):
    catalog, job, blob, oracle = deepcopy(spec)
    succeeds = mode in ("success", "progress")
    cache = root / "cache"
    env = dict(
        os.environ,
        MUXRT_CACHE=str(cache),
        MUXRT_FETCH_STALL_SECS="1" if mode in ("stall", "progress") else "15",
    )
    if baseline:
        env = comparison_env(env)
    gates = {
        s: Event()
        for s in ["primary", "sdk", "service", "release", "sdk-copy", "service-copy"]
    }
    gets = Counter()
    device = catalog["plans"][0]["compute"][0]
    busy = None
    if oracle:
        busy = (
            Path("/sys/bus/pci/devices") / device.split(":", 1)[1] / "npu_busy_time_us"
        )
    independent = b"[[0,1,0],[1,0,0]]"

    class Origin(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.lstrip("/")
            gets[path] += 1
            body = blob
            if path.startswith("marker-"):
                body = path.encode()
            elif path == "independent":
                body = independent
            elif mode == "corrupt" and path == "primary":
                body = bytes([blob[0] ^ 1]) + blob[1:]
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if path == "primary":
                if mode == "kill":
                    self.wfile.write(body[:32768])
                    self.wfile.flush()
                    body = body[32768:]
                gates["primary"].set()
                gates["release"].wait(15)
            try:
                if path == "primary" and mode == "progress":
                    # Keep bytes arriving over a transfer longer than the one-second stall limit.
                    part = len(body) // 5
                    for _ in range(4):
                        self.wfile.write(body[:part])
                        self.wfile.flush()
                        body = body[part:]
                        time.sleep(0.35)
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
            if path.startswith("marker-"):
                gates[path.removeprefix("marker-")].set()
            elif path in ("sdk", "service"):
                gates[path + "-copy"].set()

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Origin) as server:
        base = f"http://127.0.0.1:{server.server_port}"

        def item(path, data):
            return dict(
                source=f"{base}/{path}", sha256=hashlib.sha256(data).hexdigest()
            )

        def deployment(who):
            result = deepcopy(catalog)
            (plan,) = result["plans"]
            plan["release"] = {"model": item(who, blob)}
            if who != "primary":
                marker = "marker-" + who
                plan["release"]["a.marker"] = item(marker, marker.encode())
            return result

        job = dict(job, id="one", plan=catalog["plans"][0]["id"], trace=True)

        def start_sdk(label, spec):
            manifest = root / f"{label}.json"
            manifest.write_text(json.dumps(spec))
            return subprocess.Popen(
                [sdk, manifest, spec["plans"][0]["id"]],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                text=True,
            )

        def finish(proc, request):
            out, err = proc.communicate(json.dumps(request) + "\n", timeout=12)
            return (json.loads(out)["ok"] if proc.returncode == 0 else None, err)

        def verify(output):
            if oracle:
                ((name, expected),) = oracle.items()
                actual = output["tensors"][name]
                assert actual["shape"] == expected["shape"]
                assert all(
                    abs(x - y) <= 0.1 + 0.02 * abs(y)
                    for x, y in zip(actual["values"], expected["values"], strict=True)
                )
            else:
                assert output == {"vectors": [[1, 0], [0, 1]]}, output

        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            with (
                serve(root, deployment("service"), env, binary=engine) as sock,
                ThreadPoolExecutor(3) as pool,
            ):
                initial_busy = int(busy.read_text()) if busy else 0
                leader = start_sdk("primary", deployment("primary"))
                primary_result = pool.submit(finish, leader, job)
                try:
                    assert gates["primary"].wait(5)
                    peer = start_sdk("sdk", deployment("sdk"))
                    sdk_result = pool.submit(finish, peer, job)
                    service_result = pool.submit(call, sock, job)
                    assert all(gates[k].wait(5) for k in ("sdk", "service"))
                    # A different digest must be able to install while the first GET is held open.
                    other, other_job, _, _ = inputs(None)
                    other["plans"][0]["release"] = {
                        "model": item("independent", independent)
                    }
                    other_output, err = finish(
                        start_sdk("independent", other), other_job
                    )
                    assert other_output == {"vectors": [[0, 1], [1, 0]]}, (
                        other_output,
                        err,
                    )
                    assert not primary_result.done()
                    if baseline:
                        assert all(
                            gates[k + "-copy"].wait(5) for k in ("sdk", "service")
                        )
                    elif mode != "stall":
                        assert not sdk_result.done() and not service_result.done()
                    if mode == "kill":
                        (partial,) = (cache / "objects/.transfers").glob("*.part")
                        end = time.monotonic() + 3
                        while partial.stat().st_size == 0:
                            assert time.monotonic() < end
                            time.sleep(0.005)
                        leader.kill()
                    if mode == "stall":
                        value, err = primary_result.result(timeout=8)
                        assert value is None and "transfer timed out" in err, err
                    delivery = time.monotonic()
                    gates["release"].set()
                    primary, err = primary_result.result(timeout=8)
                    if succeeds:
                        verify(primary)
                        if mode == "progress":
                            assert time.monotonic() - delivery > 1
                    elif mode == "corrupt":
                        assert primary is None and "digest mismatch" in err
                    else:
                        assert primary is None
                    sdk_output, err = sdk_result.result(timeout=10)
                    assert sdk_output is not None, err
                    service_output = service_result.result(timeout=10)
                    verify(sdk_output)
                    verify(service_output["ok"])
                    assert sdk_output == service_output["ok"]
                    copies = sum(gets[k] for k in ("primary", "sdk", "service"))
                    assert copies == (3 if baseline else 1 if succeeds else 2), gets
                    assert not list((cache / "objects/.transfers").glob("*.part"))
                    # Rebuild the leader's original release from the verified object.
                    before = gets.copy()
                    result, err = finish(start_sdk("again", deployment("primary")), job)
                    assert result == sdk_output and gets == before, err
                    evidence = {}
                    if busy:
                        delta = int(busy.read_text()) - initial_busy
                        assert delta > 0
                        (tick,) = service_output["trace"]
                        telemetry = tick["resources"]
                        assert telemetry["completed_submissions"] == 1
                        evidence.update(npu_busy_delta_us=delta, service_submissions=1)
                    return dict(
                        **evidence,
                        shared_object_gets=copies,
                        object_bytes=len(blob),
                        independent_completed_while_primary_blocked=True,
                        original_release_reopened_without_network=True,
                        sdk_and_service_outputs_equal=True,
                        device=device,
                    )
                finally:
                    gates["release"].set()
                    if leader.poll() is None:
                        leader.kill()
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--mnist", type=Path)
    cli.add_argument("--baseline-sdk", type=Path)
    cli.add_argument("--baseline-engine", "--baseline-edge", type=Path)
    args = cli.parse_args()
    spec = inputs(args.mnist)
    results = {}
    if bool(args.baseline_sdk) != bool(args.baseline_engine):
        cli.error("supply both baseline binaries")
    if args.baseline_sdk:
        with tempfile.TemporaryDirectory() as temp:
            results["before"] = trial(
                Path(temp),
                spec,
                "success",
                args.baseline_sdk.resolve(),
                args.baseline_engine.resolve(),
                True,
            )
    for mode in ["success", "progress", "corrupt", "stall", "kill"]:
        with tempfile.TemporaryDirectory() as temp:
            results[mode] = trial(
                Path(temp),
                spec,
                mode,
                CURRENT / "examples/stream_input",
                CURRENT / "muxrt",
            )
    args.output.write_text(json.dumps(results, indent=2) + "\n")
