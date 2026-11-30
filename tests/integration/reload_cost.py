"""Measure the two BGE replicas, force both out with Kev, then route an unpinned embedding."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from tests.integration.service import ROOT, call
from tests.integration.service_relocation import wait_for


def replay(catalog):
    config = json.loads(catalog.read_text())
    models = {p["model"]:p for p in config["plans"]}
    base = models["bge-small-zh-v1.5"]
    kev = models["kev-0.8b"]
    gpu, = base["compute"]
    plain = dict(base, id="bge-plain", load_ms=10000, step_ms=1)
    warmed = dict(base, id="bge-with-warmup", load_ms=1, step_ms=1,
                  warmup={"texts":["天气预报" * 48] * 4})
    names = [plain["id"], warmed["id"]]
    config.update(plans=[plain,warmed,kev],prewarm=names)
    config["devices"].update({gpu:2850,"cpu:0":6000})
    decision = dict(id="decision",plan=kev["id"],task="classify",trace=True,
                    input=dict(state="The parcel was delivered to Marie.", question="Who received the parcel?",
                               options=["David","Marie"]))
    request = dict(id="unpinned",model=base["model"],task="embedding",trace=True,
                   input=dict(texts=["公交车在哪里换乘？"]))
    with tempfile.TemporaryDirectory() as tmp, tempfile.NamedTemporaryFile(mode="w",dir=catalog.parent) as manifest:
        json.dump(config,manifest)
        manifest.flush()
        sock = Path(tmp)/"muxrt.sock"
        server = subprocess.Popen([ROOT/"target/release/muxrt","serve",manifest.name,sock],
                                  env=dict(os.environ,MUXRT_POLICY="interactive"),start_new_session=True)
        try:
            wait_for(sock,names[-1],"ready")
            instances = call(sock,{"instances":True})["instances"]
            measured = {k:instances[k]["lifecycle"]["last_load_ms"] for k in names}
            retired = []
            with ThreadPoolExecutor(1) as clients:
                fg = clients.submit(call,sock,decision)
                while not fg.done():
                    states = call(sock,{"instances":True})["instances"]
                    retired.extend(k for k in names if k not in retired and states[k]["state"] == "unloaded")
                    time.sleep(.01)
                finished = fg.result()
            assert finished["ok"]["option_index"] == 1,finished
            assert retired == sorted(names,key=measured.get), (retired,measured)
            routed = call(sock,request)
            assert routed["plan"] == retired[0],routed["plan"]
            for name in names:
                ref = call(sock,dict(request,id="pinned",plan=name))
                assert ref["ok"] == routed["ok"]
            vector, = routed["ok"]["vectors"]
            return dict(device=gpu, budgets=config["devices"], declared_load_ms={p["id"]:p["load_ms"] for p in [plain,warmed]},
                        measured_cold_load_ms=measured, unload_order=retired, selected_plan=routed["plan"],
                        kev_result=finished["ok"], embedding_dimensions=len(vector), matches_both_pinned_outputs=True,
                        vector_sha256=hashlib.sha256(json.dumps(vector,separators=(",",":")).encode()).hexdigest())
        finally:
            if server.poll() is None: os.killpg(server.pid,signal.SIGTERM)
            server.wait(timeout=20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(replay(args.catalog),indent=2)+"\n")
