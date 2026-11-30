"""Replay a short decision during generation on one shared CUDA device."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
import time

from tests.integration.service import ROOT, call, chat


def replay(catalog, limited):
    config = json.loads(catalog.read_text())
    plans = config["plans"]
    devices = {tuple(p["compute"]) for p in plans}
    assert len(devices) == 1
    device, = devices.pop()
    assert device.startswith("cuda:")
    prompt = "Copy these words exactly: " + "red blue green gold " * 16
    long = chat("background", prompt, 48)
    short = dict(id="decision", model="kev-0.8b", task="classify", priority=8,
                 trace=True, input=dict(state="The parcel was delivered to Marie.",
                 question="Who received the parcel?", options=["David", "Marie"]))
    with tempfile.TemporaryDirectory() as tmp:
        sock = Path(tmp) / "muxrt.sock"
        if limited:
            budget = max(sum(p[k].get(device, 0) for k in ("resident_mib", "session_mib", "work_mib")) for p in plans)
            assert budget < sum(p["resident_mib"][device] for p in plans)
            config["devices"][device] = budget
            catalog = Path(tmp) / "limited.json"
            catalog.write_text(json.dumps(config))
        server = subprocess.Popen([ROOT / "target/release/muxrt", "serve", catalog, sock])
        try:
            for _ in range(500):
                if sock.exists() or server.poll() is not None:
                    break
                time.sleep(0.01)
            ref = call(sock, dict(long, id="reference"))
            decision = call(sock, dict(short, id="warm"))
            assert "ok" in ref and "ok" in decision, (ref, decision)
            if limited:
                # Warm the generator after the isolated decision evicted it.
                warm = call(sock, chat("warm-generator", "Hello", 1))
                assert "ok" in warm, warm
                with ThreadPoolExecutor(2) as client:
                    background = client.submit(call, sock, long)
                    time.sleep(0.10)
                    foreground = client.submit(call, sock, short)
                    time.sleep(0.15)
                    assert not foreground.done() and not background.done()
                    ack = call(sock, {"cancel": "background"})
                    ended, front = background.result(), foreground.result()
                assert ack.get("cancel_requested") and ended.get("error") == "cancelled"
                assert front["ok"] == decision["ok"]
                release = front["instance_lifecycle"][warm["plan"]]["last_unload"]
                assert release["released_reservation_mib"][device] > 0
                return dict(device=device, budget_mib=budget, decision=front,
                            cancelled=ended, release=release, matches_isolated=True)
            with ThreadPoolExecutor(1) as client:
                background = client.submit(call, sock, long)
                time.sleep(0.10)
                front = call(sock, short)
                back = background.result()
                cancelled = client.submit(call, sock, dict(long, id="cancel-me"))
                time.sleep(0.10)
                ack = call(sock, {"cancel": "cancel-me"})
                ended = cancelled.result()
            after = call(sock, dict(short, id="after"))
            assert back["ok"] == ref["ok"]
            assert front["ok"] == decision["ok"] == after["ok"]
            assert back["trace"][0]["turn"] < front["trace"][0]["turn"] <= front["trace"][-1]["turn"] < back["trace"][-1]["turn"]
            assert ack.get("cancel_requested") and ended.get("error") == "cancelled"
            return dict(device=device, background=back, decision=front, cancelled=ended,
                        after_cancel=after, matches_isolated=True)
        finally:
            server.terminate()
            server.wait(timeout=20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limited", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(replay(args.catalog, args.limited), indent=2) + "\n")
