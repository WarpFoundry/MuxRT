"""Run two active text replicas and a foreground decision in a constrained shared service."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile

from tests.integration.service import ROOT, call, chat
from tests.integration.service_relocation import wait_for


def replay(catalog, enabled):
    config = json.loads(catalog.read_text())
    plans = {p["model"]: p for p in config["plans"]}
    text = plans["Qwen3.5-0.8B"]
    gpu, = text["compute"]
    a, b = "text-a", "text-b"
    decision = plans["kev-0.8b"]
    config["plans"] = [dict(text, id=a, step_ms=1), dict(text, id=b, step_ms=500), decision]
    config["prewarm"] = [a, b]
    config["pressure_migration"] = enabled
    config["devices"][gpu] = 5500
    config["devices"]["cpu:0"] = 6500
    first = chat("mobile", "Count from one to one hundred, spelling every number.", 64)
    second = dict(chat("pinned", "List the names of all countries in alphabetical order.", 64), plan=b)
    fg = dict(id="foreground", model=decision["model"], task="classify", priority=12, trace=True,
              input=dict(state="The parcel was delivered to Marie.", question="Who received the parcel?",
                         options=["David", "Marie"]))
    with tempfile.TemporaryDirectory() as folder, tempfile.NamedTemporaryFile(mode="w", dir=catalog.parent) as manifest:
        json.dump(config, manifest)
        manifest.flush()
        sock = Path(folder)/"muxrt.sock"
        server = subprocess.Popen([ROOT/"target/release/muxrt", "serve", manifest.name, sock],
                                  env=dict(os.environ, MUXRT_POLICY="interactive"), start_new_session=True)
        try:
            wait_for(sock, b, "ready")
            references = [call(sock, dict(q, id="reference", plan=a))["ok"] for q in (first, second)]
            with ThreadPoolExecutor(2) as pool:
                mobile = pool.submit(call, sock, first)
                wait_for(sock, a, "busy")
                pinned = pool.submit(call, sock, second)
                wait_for(sock, b, "busy")
                foreground = call(sock, fg)
                moved, stayed = mobile.result(), pinned.result()
            assert [moved["ok"], stayed["ok"]] == references
            assert foreground["ok"] == call(sock, dict(fg, id="reference-kev"))["ok"]
            changes = [s for s in moved["trace"] if s["phase"] == "relocate"]
            assert stayed["plan"] == b and not any(s["phase"] == "relocate" for s in stayed["trace"])
            end = foreground["trace"][-1]["finish_us"]
            if enabled:
                assert len(changes) == 1 and changes[0]["resources"]["waiting_request"] == fg["id"], changes
                assert changes[0]["resources"]["restored"] and moved["plan"] == b
                assert all(end < r["trace"][-1]["finish_us"] for r in [moved, stayed])
            else:
                assert not changes and moved["plan"] == a
                assert any(end > r["trace"][-1]["finish_us"] for r in [moved, stayed])
            unloaded = {name:row["last_unload"] for name,row in foreground["instance_lifecycle"].items()
                        if "last_unload" in row}
            return dict(device=gpu, budgets_mib=config["devices"], pressure_migration=enabled,
                        relocations=changes, unloaded=unloaded, foreground_dispatch_ms=foreground["first_dispatch_ms"],
                        foreground_elapsed_ms=foreground["elapsed_ms"],
                        foreground_result=foreground["ok"], standalone_matches=[True,True,True],
                        compared_token_counts=[len(result["token_ids"]) for result in references],
                        final_plans=[moved["plan"],stayed["plan"],foreground["plan"]],
                        finish_us={r["id"]:r["trace"][-1]["finish_us"] for r in [foreground,moved,stayed]})
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
            server.wait(timeout=20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    trials = [replay(args.catalog, enabled) for enabled in (False, True)]
    args.output.write_text(json.dumps(trials, indent=2) + "\n")
