"""Exercise compiled artifact rejection, user cancellation and GPU/NPU shared-memory admission."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from tests.plugins.intel_npu import tensor
from tests.runtime.host_park import wait_owners
from tests.integration.service import ROOT, call, chat


def trial(catalog, folder):
    cat = json.loads(catalog.read_text())
    npu = next(p for p in cat["plans"] if p["plugin"] == "intel-npu")
    gpu = next(p for p in cat["plans"] if p["model"] == "Qwen3.5-0.8B" and p["compute"][0].startswith("cuda:"))
    digit = dict(id="digit",task=npu["tasks"][0],plan=npu["id"],trace=True,
                 input={"tensors":tensor(folder/"test_data_set_0/input_0.pb")})
    gpu_job = chat("background","Count in English from one to one hundred.",48)
    gpu_job["plan"] = gpu["id"]
    with tempfile.TemporaryDirectory() as temp:
        manifest = Path(temp)/"catalog.json"
        errors = {}
        for field, value, reason in [("sha256","0"*64,"digest mismatch"),
                                     ("ports",{},"signature differs"),
                                     ("min_graph_version",[1,65535],"incompatible device")]:
            invalid = copy.deepcopy(npu)
            invalid["options"][field] = value
            manifest.write_text(json.dumps(dict(cat,plans=[invalid])))
            result = subprocess.run([ROOT/"target/release/examples/stream_input",manifest,npu["id"]],
                                    text=True,input=json.dumps(digit)+"\n",capture_output=True)
            assert result.returncode and reason in result.stderr,result.stderr
            errors[field] = result.stderr.strip()
        cat["plans"] = [gpu,npu]
        # Capacity fits either model by itself, and is below their combined resident bytes.
        limit = gpu["resident_mib"]["cpu:0"] + npu["resident_mib"]["cpu:0"] - 1
        cat["devices"]["cpu:0"] = limit
        manifest.write_text(json.dumps(cat))
        address = Path(temp)/"service.sock"
        server = subprocess.Popen([ROOT/"target/release/muxrt","serve",manifest,address],start_new_session=True)
        try:
            for _ in range(500):
                if address.exists(): break
                assert server.poll() is None
                time.sleep(.01)
            ref = call(address,dict(gpu_job,id="alone"))["ok"]
            with ThreadPoolExecutor(3) as pool:
                background = pool.submit(call,address,gpu_job)
                snap = wait_owners(address,"session",[gpu_job["id"]])
                cancelled = pool.submit(call,address,dict(digit,id="drop"))
                # Wait until submitted; cancellation acknowledges only a known live job.
                deadline = time.monotonic()+3
                while time.monotonic() < deadline:
                    ack = call(address,{"cancel":"drop"})
                    if ack.get("cancel_requested"): break
                    time.sleep(.005)
                assert ack.get("cancel_requested") and cancelled.result().get("error") == "cancelled"
                foreground = pool.submit(call,address,digit)
                time.sleep(.05)
                assert not foreground.done() and not background.done()
                waiting = call(address,{"resources":True})
                assert all(r.get("plan") != npu["id"] for r in waiting["owners"])
                text = background.result()
                classified = foreground.result()
            assert ref == text["ok"]
            logits, = classified["ok"]["tensors"].values()
            assert logits["values"].index(max(logits["values"])) == 3
            assert classified["trace"][0]["dispatch_us"] >= text["trace"][-1]["finish_us"]
            final = call(address,{"resources":True})
            assert all(r["plan"] == npu["id"] and r["kind"] == "resident" for r in final["owners"])
            return dict(rejections=errors,shared_limit_mib=limit,cancelled_while_waiting=True,
                        gpu_tokens=len(ref["token_ids"]),gpu_matches_alone=True,gpu_last_finish_us=text["trace"][-1]["finish_us"],
                        npu_dispatch_us=classified["trace"][0]["dispatch_us"],npu_wait_ms=classified["first_dispatch_ms"],
                        gpu_active=snap,waiting=waiting,after_npu=final)
        finally:
            try: os.killpg(server.pid,signal.SIGTERM)
            except ProcessLookupError: pass
            server.wait(timeout=15)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog",type=Path)
    parser.add_argument("mnist",type=Path)
    args=parser.parse_args()
    print(json.dumps(trial(args.catalog,args.mnist),indent=2))
