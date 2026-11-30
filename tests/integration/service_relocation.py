"""Replay admission, rollback and commit between two GPU workers on the same device."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from tests.integration.service import ROOT, call, chat


def wait_for(sock, plan, expected):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if sock.exists() and call(sock, {"instances": True})["instances"][plan]["state"] == expected:
            return
        time.sleep(.01)
    raise RuntimeError(f"{plan} did not reach {expected}")


def trial(catalog):
    conf = json.loads(catalog.read_text())
    original = next(p for p in conf["plans"] if p["model"] == "Qwen3.5-0.8B")
    source, dest = "text-a", "text-b"
    conf["plans"] = [dict(original, id=name) for name in (source, dest)]
    conf["prewarm"] = [source, dest]
    request = chat("moving", "Count slowly from 1 to 100, spelling out every number.", 64)
    with tempfile.TemporaryDirectory() as temp, tempfile.NamedTemporaryFile(mode="w", dir=catalog.parent) as manifest:
        json.dump(conf, manifest)
        manifest.flush()
        sock = Path(temp) / "muxrt.sock"
        server = subprocess.Popen([ROOT/"target/release/muxrt", "serve", manifest.name, sock],
                                  env=dict(os.environ, MUXRT_POLICY="round-robin"), start_new_session=True)
        try:
            wait_for(sock, dest, "ready")
            control = call(sock, dict(request, id="control", plan=source))
            expected = control["ok"]["token_ids"]
            assert len(expected) >= 8
            move = dict(relocate=request["id"], target=dest)
            with ThreadPoolExecutor(1) as client:
                response = client.submit(call, sock, request)
                wait_for(sock, source, "busy")
                capacity = call(sock, dict(move, staging_mib=conf["devices"]["cpu:0"]+1))
                assert "insufficient transfer capacity" in capacity["error"], capacity
                denied = call(sock, dict(move, staging_mib=0))
                assert "checkpoint_export needs" in denied["error"], denied
                moved = call(sock, dict(move, staging_mib=64))
                assert moved.get("target") == dest, moved
                if original.get("lazy_session_domains"):
                    device, = original["compute"]
                    assert moved["destination"]["session_allocated_bytes"][device] > 0
                    assert moved["source_release"]["shared_session_bytes"] == {device: 0}
                ended = response.result()
            assert ended["plan"] == dest and ended["ok"]["token_ids"] == expected, ended
            moves = [step for step in ended["trace"] if step["phase"] == "relocate"]
            assert [step["resources"]["restored"] for step in moves] == [False, True]
            assert "serialized_bytes" not in moves[0]["resources"]
            assert moves[1]["resources"]["serialized_bytes"] == moved["serialized_bytes"] == moved["snapshot"]["bytes"]
            return dict(model=original["model"], device=original["compute"], compared_tokens=len(expected),
                        identical_token_ids=True, final_plan=ended["plan"], admission_error=capacity["error"],
                        staging_error=denied["error"], transfers=moves, worker_reports=moved)
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
            server.wait(timeout=20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    args.report.write_text(json.dumps(trial(args.catalog), indent=2) + "\n")
