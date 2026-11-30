"""Replay short and long resident tails under the same GPU and host admission limits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile

from tests.runtime.host_park import wait_owners
from tests.integration.service import ROOT, call, chat
from tests.integration.service_relocation import wait_for


def replay(catalog, binary, limit, expect_drain):
    config = json.loads(catalog.read_text())
    plans = {p["model"]: p for p in config["plans"]}
    text, kev = plans["Qwen3.5-0.8B"], plans["kev-0.8b"]
    # Complete this short prompt in the opening dispatch. Both service versions see
    # the foreground arrival at the first decode boundary.
    text = dict(text, chunk=64)
    gpu, = text["compute"]
    config.update(plans=[text, kev], prewarm=[text["id"]], pressure_migration=True)
    config["devices"].update({gpu: 3000, "cpu:0": 4600})
    background = dict(chat("generation", "List the countries of the world in alphabetical order.", limit),
                      plan=text["id"])
    decision = dict(id="decision", model=kev["model"], task="classify", trace=True, priority=12,
                    input=dict(state="The parcel was delivered to Marie.", question="Who received the parcel?",
                               options=["David", "Marie"]))
    with tempfile.TemporaryDirectory() as tmp, tempfile.NamedTemporaryFile(mode="w", dir=catalog.parent) as manifest:
        json.dump(config, manifest)
        manifest.flush()
        sock = Path(tmp) / "muxrt.sock"
        server = subprocess.Popen([binary, "serve", manifest.name, sock],
                                  env=dict(os.environ, MUXRT_POLICY="interactive"), start_new_session=True)
        try:
            wait_for(sock, text["id"], "ready")
            control = call(sock, dict(background,id="reference"))["ok"]
            with ThreadPoolExecutor(1) as clients:
                future = clients.submit(call,sock,background)
                wait_owners(sock,"session",[background["id"]])
                fg = call(sock,decision)
                bg = future.result()
            assert bg["ok"] == control and len(control["token_ids"]) == limit
            assert fg["ok"] == call(sock,dict(decision,id="reference-decision"))["ok"]
            events = [s for s in bg["trace"] if s["phase"] in ("park","restore")]
            state = fg["instance_lifecycle"][text["id"]]
            if expect_drain:
                assert state.get("last_drain",{}).get("waiting_request") == decision["id"],state
                assert not events and bg["trace"][-1]["finish_us"] <= fg["trace"][0]["dispatch_us"]
            else:
                assert [s["phase"] for s in events] == ["park","restore"], bg["trace"]
                assert events[0]["finish_us"] <= fg["trace"][0]["dispatch_us"] < events[1]["dispatch_us"]
            return dict(limit=limit, device=gpu, budget_mib=config["devices"], token_ids=control["token_ids"],
                        matches_standalone=True, decision_output=fg["ok"], park_and_restore=events,
                        last_drain=state.get("last_drain"), measured_load_ms=state["last_load_ms"],
                        foreground_first_dispatch_ms=fg["first_dispatch_ms"],foreground_elapsed_ms=fg["elapsed_ms"],
                        background_elapsed_ms=bg["elapsed_ms"], foreground_finish_us=fg["trace"][-1]["finish_us"],
                        background_finish_us=bg["trace"][-1]["finish_us"])
        finally:
            if server.poll() is None:
                os.killpg(server.pid,signal.SIGTERM)
            server.wait(timeout=20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--baseline",type=Path,help="previous engine binary without remaining-step feedback")
    args = p.parse_args()
    results = {}
    if args.baseline:
        results["previous_short"] = replay(args.catalog,args.baseline,6,False)
    for label,limit,drain in [("short",6,True),("long",96,False)]:
        results[label] = replay(args.catalog,ROOT/"target/release/muxrt",limit,drain)
    if args.baseline:
        assert results["short"]["token_ids"] == results["previous_short"]["token_ids"]
    args.output.write_text(json.dumps(results,indent=2)+"\n")
