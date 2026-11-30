"""Interrupt two live sessions on one GPU worker, run a foreground model and reload their state."""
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
from tests.integration.service_relocation import wait_for


def wait_owners(sock, kind, ids):
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        snapshot = call(sock, {"resources": True})
        found = {r.get("request") for r in snapshot["owners"] if r["kind"] == kind}
        if set(ids) <= found:
            return snapshot
        time.sleep(.01)
    raise TimeoutError((kind, ids, snapshot))


def trial(catalog, enabled, cancel=False):
    config = json.loads(catalog.read_text())
    models = {p["model"]: p for p in config["plans"]}
    text, decision = models["Qwen3.5-0.8B"], models["kev-0.8b"]
    gpu, = text["compute"]
    config.update(plans=[text, decision], prewarm=[text["id"]], pressure_migration=enabled)
    config["devices"].update({gpu: 3000, "cpu:0": 4600})
    jobs = [chat("one", "Count in English from one to one hundred.", 40),
            chat("two", "List the countries of the world in alphabetical order.", 40)]
    for job in jobs:
        job["plan"] = text["id"]
    fg = dict(id="decision", model=decision["model"], task="classify", priority=12, trace=True,
              input=dict(state="The parcel was delivered to Marie.", question="Who received the parcel?",
                         options=["David", "Marie"]))
    with tempfile.TemporaryDirectory() as tmp, tempfile.NamedTemporaryFile(mode="w", dir=catalog.parent) as manifest:
        json.dump(config, manifest)
        manifest.flush()
        sock = Path(tmp)/"muxrt.sock"
        server = subprocess.Popen([ROOT/"target/release/muxrt", "serve", manifest.name, sock],
                                  env=dict(os.environ, MUXRT_POLICY="interactive"), start_new_session=True)
        try:
            wait_for(sock, text["id"], "ready")
            expected = [call(sock, dict(job,id="reference"))["ok"] for job in jobs]
            with ThreadPoolExecutor(3) as clients:
                bg = [clients.submit(call, sock, job) for job in jobs]
                ids = [j["id"] for j in jobs]
                wait_owners(sock,"session",ids)
                foreground = clients.submit(call,sock,fg)
                checkpoint = None
                if enabled:
                    checkpoint = wait_owners(sock,"host_checkpoint",ids)
                    assert not any(r.get("plan") == text["id"] and r["kind"] == "resident" for r in checkpoint["owners"])
                    if cancel:
                        assert call(sock,{"cancel":"two"})["cancel_requested"]
                        dropped = call(sock,{"resources":True})
                        assert all(r.get("request") != "two" for r in dropped["owners"])
                answer = foreground.result()
                results = [future.result() for future in bg]
            assert answer["ok"] == call(sock,dict(fg,id="reference-kev"))["ok"],answer
            traces = {}
            for i,result in enumerate(results):
                if cancel and i==1:
                    assert result["error"]=="cancelled",result
                    continue
                assert result["ok"] == expected[i] and result["plan"]==text["id"],result
                events=[t for t in result["trace"] if t["phase"] in ("park","restore")]
                assert [t["phase"] for t in events] == (["park","restore"] if enabled else [])
                if enabled:
                    assert events[0]["resources"]["checkpoint_bytes"] == events[1]["resources"]["checkpoint_bytes"]
                    assert events[0]["finish_us"] <= answer["trace"][0]["dispatch_us"] < events[1]["dispatch_us"]
                traces[result["id"]] = dict(events=events,token_ids=result["ok"]["token_ids"])
            assert all(r["kind"] != "host_checkpoint" for r in call(sock,{"resources":True})["owners"])
            return dict(device=gpu, budgets=config["devices"], enabled=enabled, cancelled=cancel, checkpoint=checkpoint,
                        traces=traces, foreground_dispatch_ms=answer["first_dispatch_ms"], foreground_elapsed_ms=answer["elapsed_ms"],
                        foreground_output=answer["ok"], unparked_outputs_match_references=True)
        finally:
            if server.poll() is None:
                os.killpg(server.pid,signal.SIGTERM)
            server.wait(timeout=20)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog",type=Path)
    p.add_argument("result",type=Path)
    p.add_argument("--mode",choices=["enabled","disabled","cancel"],default="enabled")
    args=p.parse_args()
    args.result.write_text(json.dumps(trial(args.catalog,args.mode!="disabled",args.mode=="cancel"),indent=2)+"\n")
