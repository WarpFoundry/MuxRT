"""Replay two graph tasks on a single installed service with isolated controls."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import subprocess
from threading import Barrier
import time

from builders.graph.device import CudaDevice
from builders.graph.batch import sha
from .graph_group import serving, call
from .graph_service import memory


def exercise(host, decoder, diffusion, env, prompt, ids, reference):
    rgb = json.loads(reference.read_bytes())["rgb_sha256"][0]
    deploy = decoder/"mixed.json"
    models = [dict(path=str(folder/"package"), device="gpu", prewarm=True) for folder in (decoder, diffusion)]
    deploy.write_text(json.dumps(dict(models=models)))
    runtime = dict(env, MUXRT_POLICY="round-robin")
    plans = json.loads(subprocess.check_output([host, "resolve", deploy], env=runtime))["plans"]
    if len(plans) != 2 or len(plans[0]["compute"]) != 1 or plans[0]["compute"] != plans[1]["compute"]:
        raise ValueError("expected two plans sharing one device")
    names = {p["model"] for p in plans}
    if len(names) != 2 or "graph" not in names:
        raise ValueError("ambiguous mixed deployment")
    other, = names - {"graph"}
    manifests = {p["model"]: p["release"]["muxrt_model.json"]["sha256"] for p in plans}
    for name, folder in (("graph", decoder), (other, diffusion)):
        if manifests[name] != sha(folder/"package/muxrt_model.json"):
            raise ValueError("service resolved a different package")
    jobs = dict(text=dict(model="graph", task="forward", input=prompt),
                image=dict(model=other, task="diffuse", input=dict(seed=123, steps=7)))
    device = CudaDevice(host)
    if plans[0]["compute"][0] != device.queue:
        raise ValueError("expected CUDA placement")
    with serving(host, deploy, env=runtime) as (sock, proc), ThreadPoolExecutor(2) as pool:
        def pair(i):
            barrier = Barrier(2, timeout=10)

            def request(task):
                key = f"{task}-{i}"
                barrier.wait()
                reply = call(sock, dict(jobs[task], trace=True, id=key))
                if "ok" not in reply or reply.get("id") != key:
                    raise ValueError(str(reply)[:240])
                out = reply["ok"]
                if task == "text":
                    value = out["token_ids"]
                    if value != ids:
                        raise ValueError("mixed decoder mismatch")
                else:
                    value = hashlib.sha256(bytes(out["rgb"])).hexdigest()
                    if value != rgb or out["width"] != 32 or out["height"] != 32:
                        raise ValueError("mixed diffusion mismatch")
                return task, dict(output=value, turns=[s["turn"] for s in reply["trace"]])

            order = ("image", "text") if i % 2 else ("text", "image")
            return dict(pool.map(request, order))

        pair(-1)
        before = memory(device, proc, 2)
        pairs = [pair(i) for i in range(4)]
        after = memory(device, proc, 2)
        if before.keys() != after.keys():
            raise ValueError("resident workers changed")
    for _ in range(30):
        if not after.keys() & device.processes().keys():
            break
        time.sleep(.1)
    else:
        raise RuntimeError("CUDA workers still resident after shutdown")
    return dict(host_sha256=sha(host), probe_sha256=sha(host.with_name("muxrt-cuda-probe")),
                diffusion_manifest_sha256=manifests[other], decoder_manifest_sha256=manifests["graph"],
                device_sha256=hashlib.sha256(plans[0]["compute"][0].encode()).hexdigest(),
                hardware=device.hardware, image_input=jobs["image"]["input"], pairs=pairs, released=True,
                workers=[dict(before_mib=before[pid], after_mib=after[pid]) for pid in sorted(before)])
