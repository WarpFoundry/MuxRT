"""Run standalone imported denoiser packages and export their observed physical graph."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from denoise_plan import check_samples, requests


def evaluate(host, folder, cache, observe):
    package = folder/"package"
    manifest = json.loads((package/"muxrt_model.json").read_bytes())
    deployment = folder/"deploy.json"
    target = manifest["targets"]["cuda"]
    nodes = target["execution_plan"]["tasks"]["diffuse"]["phases"]["denoise"]["nodes"]
    env = dict(os.environ, MUXRT_CACHE=str(cache), PATH="/nonexistent", MUXRT_POLICY="round-robin")
    env.pop("PYTHONPATH", None)
    jobs = requests()
    for job in jobs:
        job["model"] = manifest["model"]
    cmd = [host, "run", deployment]
    if observe:
        probe = dict(jobs[0], input=dict(seed=123, steps=2, trace_tensors=True, trace_state_inputs=True))
        response = json.loads(subprocess.check_output(cmd, input=json.dumps(probe)+"\n", text=True,
            env=dict(env, MUXRT_MEASURE_WORKER_STEPS="1"), timeout=120))
        first, second = [s["resources"]["operators"] for s in response["trace"]]
        check_samples(nodes, first, second)
        observation = dict(nodes=nodes, outputs=first, continuation_outputs=second,
            session_mib=target["session_mib"]["$device"],
            descriptor_sha256=hashlib.sha256((package/"plugin.json").read_bytes()).hexdigest(),
            worker_sha256=hashlib.sha256((package/"worker").read_bytes()).hexdigest())
        with observe.open("x") as stream:
            json.dump(observation, stream)
    replies = subprocess.check_output(cmd, text=True, env=env, timeout=180,
        input="".join(json.dumps(job)+"\n" for job in jobs))
    results = sorted(map(json.loads, replies.splitlines()), key=lambda r: int(r["id"]))
    images = []
    for reply, job in zip(results, jobs, strict=True):
        assert reply["id"] == job["id"]
        assert [s["phase"] for s in reply["trace"]] == ["denoise"]*job["input"]["steps"]
        image = reply["ok"]
        assert image["height"] == image["width"] == 32 and len(image["rgb"]) == 3072
        images.append(bytes(image["rgb"]))
    assert images[0] == images[-1] and len(set(images)) == 4
    return images, len(nodes), target["session_mib"]["$device"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("deployments", type=Path, nargs="+")
    parser.add_argument("--observations", type=Path, help="save tensor observations for the first deployment")
    args = parser.parse_args()
    gold = None
    report = []
    for folder in args.deployments:
        with tempfile.TemporaryDirectory() as cache:
            images, count, mib = evaluate(args.host, folder, cache, args.observations if gold is None else None)
        if gold is None:
            gold = images
        assert images == gold, folder.name
        report.append(dict(deployment=folder.name, physical_nodes=count, session_mib=mib))
    print(json.dumps(dict(deployments=report, rgb_sha256=[hashlib.sha256(x).hexdigest() for x in gold]), indent=2))


if __name__ == "__main__":
    main()
