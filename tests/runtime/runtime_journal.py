"""Exercise the worker journal through a real GPU service and the offline SDK."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from tests.integration.service import ROOT, call, chat


def replay(catalog):
    plans = {p["model"]: p for p in json.loads(catalog.read_text())["plans"]}
    private = "journal-private-payload-74b2"
    embed = dict(id="embed", task="embedding", model="bge-small-zh-v1.5",
                 input=dict(texts=[private]))
    sdk = [ROOT / "target/release/examples/stream_input", catalog, plans[embed["model"]]["id"]]

    def standalone(env, ident):
        run = subprocess.run(sdk, env=env, text=True, input=json.dumps(dict(embed, id=ident))+"\n",
                             capture_output=True, check=True, timeout=120)
        return json.loads(run.stdout)["ok"]

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        logs = folder / "journal"
        env = {**os.environ, "MUXRT_LOG_DIR": str(logs), "MUXRT_LOG_LEVEL": "debug",
               "MUXRT_LOG_SAMPLE_EVERY": "2", "HF_HUB_OFFLINE": "1"}
        without = standalone(dict(env, MUXRT_LOG_DIR=""), "baseline")
        invalid = folder / "regular-file"
        invalid.touch()
        assert standalone(dict(env, MUXRT_LOG_DIR=str(invalid)), "disk-error") == without
        sock = folder / "muxrt.sock"
        service = subprocess.Popen([ROOT / "target/release/muxrt", "serve", catalog, sock],
                                   env=env, start_new_session=True)
        path = logs / "muxrt.jsonl"

        def records():
            return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

        try:
            for _ in range(500):
                if sock.exists():
                    break
                assert service.poll() is None
                time.sleep(0.01)
            assert call(sock, {"observability": True})["enabled"]
            assert "error" in call(sock, dict(embed, id="bad-route", plan="missing-plan"))
            answer = call(sock, chat("chat", private, 8))
            assert "ok" in answer, answer
            assert call(sock, embed)["ok"] == without
            assert standalone(env, "sdk") == without
            entries = records()
            loaded = [e["fields"] for e in entries if e["event"] == "instance_loaded"
                      and e["pid"] == service.pid]
            victim, = [e["worker_pid"] for e in loaded if e["instance"]["model"] == "Qwen3.5-0.8B"]
            # The PID must still belong to this temporary service before simulating loss.
            assert int(Path(f"/proc/{victim}/stat").read_text().rsplit(")", 1)[1].split()[1]) == service.pid
            # This replay verifies a failed worker command in the journal. Inject
            # the exit after dispatch so an idle retirement cannot win the race.
            with ThreadPoolExecutor(1) as pool:
                os.kill(victim, signal.SIGSTOP)
                try:
                    fault = pool.submit(call, sock, chat("fault", private, 8))
                    until = time.monotonic() + 5
                    while call(sock, {"instances": True})["instances"][plans["Qwen3.5-0.8B"]["id"]]["state"] != "busy":
                        assert time.monotonic() < until
                        time.sleep(.01)
                finally:
                    os.kill(victim, signal.SIGKILL)
                failed = fault.result()
            assert failed.get("error_kind") == "worker_failure", failed
            assert call(sock, dict(embed, id="after"))["ok"] == without
            for _ in range(200):
                entries = records()
                if any(e["event"] == "request_result" and e["fields"]["request_id"] == "after" for e in entries):
                    break
                time.sleep(0.01)
            status = call(sock, {"observability": True})
            assert status["sampled_out"] > 0 and status["write_failed"] == status["queue_dropped"] == 0
            assert private not in path.read_text()
            assert any(e["event"] == "request_rejected" and e["fields"]["request_id"] == "bad-route" for e in entries)
            assert any(e["fields"].get("status") == "transport_failure" and e["fields"]["worker_pid"] == victim for e in entries)
            assert any(e["event"] == "worker_reaped" and e["fields"]["worker_pid"] == victim for e in entries)
            assert any(e["pid"] != service.pid and e["fields"].get("request_id") == "sdk" for e in entries)
            results = {e["fields"]["request_id"]: e["fields"] for e in entries if e["event"] == "request_result"}
            assert results["fault"]["status"] == "worker_failure" and results["after"]["status"] == "completed"
            assert results["chat"]["first_dispatch_ms"] == answer["first_dispatch_ms"]
            def commands(ident):
                return [e["fields"] for e in entries if e["event"] == "worker_command" and
                        (e["fields"].get("request_id") == ident or ident in e["fields"].get("request_ids", []))]
            assert commands("embed")[0]["worker_pid"] == commands("after")[0]["worker_pid"]
            return dict(models=[row["instance"] for row in loaded], events=dict(Counter(e["event"] for e in entries)),
                        service_counts=status, worker_failure=failed["error_kind"], surviving_pid_unchanged=True,
                        payload_marker_absent=True, sdk_service_baseline_identical=True,
                        unwritable_directory_output_identical=True, embedding_sha256=hashlib.sha256(json.dumps(without, sort_keys=True).encode()).hexdigest(),
                        chat_generated_tokens=len(answer["ok"]["token_ids"]))
        finally:
            if service.poll() is None:
                os.killpg(service.pid, signal.SIGTERM)
            service.wait(timeout=15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(replay(args.catalog.resolve()), indent=2) + "\n")
