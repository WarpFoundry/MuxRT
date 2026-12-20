"""Verify a native iterative plan against an independently built baseline worker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def prepare(host, checkpoint, package, work):
    folder = work / "package"
    folder.mkdir(parents=True)
    for name in ["worker", "plugin.json"]:
        shutil.copy2(package / name, folder / name)
    inspect = subprocess.check_output([folder / "worker", "--inspect", checkpoint, folder / "plugin.json"])
    info = json.loads(inspect)
    for name in info["files"]:
        (folder / name).symlink_to(checkpoint / name)
    manifest = dict(abi=1, files=info["files"] + ["plugin.json", "worker"], tasks=["diffuse"],
                    model="ddpm", targets={"cuda": dict(info["target"], native_worker="worker")})
    (folder / "muxrt_model.json").write_text(json.dumps(manifest))
    deployment = work / "deploy.json"
    deployment.write_text(json.dumps(dict(models=[dict(path="package",device="gpu",prewarm=False)])))
    env = {**os.environ, "MUXRT_CACHE": str(work / "cache"), "MUXRT_POLICY": "round-robin"}
    catalog = json.loads(subprocess.check_output([host, "resolve", deployment], env=env))
    assert bool(catalog["plans"][0].get("execution_plan")) == bool(info["target"].get("execution_plan"))
    return info, manifest, deployment, env, catalog["plans"][0]["id"]


def check_samples(nodes, first, second):
    assert [s["id"] for s in first] == [n["id"] for n in nodes]
    for node, initial, later in zip(nodes, first, second, strict=True):
        sample = later.copy()
        if "borrowed_state" in sample:
            assert node["reads"] == [sample.pop("borrowed_state")]
        assert "borrowed_state" not in initial and sample == initial


def run(host, checkpoint, package, work, jobs, planned, observations):
    info, manifest, deployment, env, plan_id = prepare(host, checkpoint, package, work)
    folder = work / "package"
    if planned:
        nodes = info["target"]["execution_plan"]["tasks"]["diffuse"]["phases"]["denoise"]["nodes"]
        assert nodes[0]["reads"] == ["latent"] and nodes[-1]["write"] == "latent"
        kinds = {n["op"].split(".")[0] for n in nodes}
        assert {"gemm", "group_norm", "attention", "nearest", "advance"} <= kinds
        graph = json.loads((package/"plugin.json").read_bytes())["denoiser"]
        logical = graph["nodes"]
        if "scratch_slots" in graph:
            slots = graph["scratch_slots"]
            for invalid, reason in ((slots[:-1], "scratch assignment count mismatch"),
                                    ([0, 0, *slots[2:]], "overlapping scratch lifetimes"),
                                    ([1, *slots[1:]], "invalid scratch slot")):
                bad = json.loads((package/"plugin.json").read_bytes())
                bad["denoiser"]["scratch_slots"] = invalid
                path = work/"bad-scratch.json"
                path.write_text(json.dumps(bad))
                rejected = subprocess.run([folder/"worker", "--inspect", checkpoint, path],
                                          capture_output=True, text=True, timeout=30)
                assert rejected.returncode and reason in rejected.stderr, rejected.stderr
        joins = [n for n in logical if n["op"] == "concat"]
        assert joins and sum(n["op"].startswith("concat.") for n in nodes) == sum(
            n.get("implementation") != "channel_view" for n in joins)
        assert kinds & {"unfold", "conv3x3"}
        for index, join in enumerate(logical, 2):
            if join.get("implementation") != "channel_view":
                continue
            # A valid first consumer must not hide an incompatible second one.
            bad = json.loads((package/"plugin.json").read_bytes())
            changed = bad["denoiser"]["nodes"]
            uses = [n for n in changed if n["inputs"][0] == index]
            if len(uses) < 2:
                continue
            uses[-1].update(op="project", kernel=3)
            path = work/"bad-view.json"
            path.write_text(json.dumps(bad))
            rejected = subprocess.run([folder/"worker", "--inspect", checkpoint, path],
                                      capture_output=True, text=True, timeout=30)
            assert rejected.returncode and "unsupported channel view consumer" in rejected.stderr
            break
    p = subprocess.run([host, "run", deployment], input="".join(json.dumps(x)+"\n" for x in jobs),
                       text=True, stdout=subprocess.PIPE, env=env, timeout=180, check=True)
    results = {r["id"]:r for r in map(json.loads,p.stdout.splitlines())}
    outputs = []
    for job in jobs:
        row = results[job["id"]]
        assert "ok" in row, row
        image = row["ok"]
        assert image["height"] == image["width"] == 32 and len(image["rgb"]) == 3072
        assert [s["phase"] for s in row["trace"]] == ["denoise"] * job["input"]["steps"]
        assert all(s["work"] == dict(unit="steps",count=1) for s in row["trace"])
        outputs.append(bytes(image["rgb"]))
    # The direct SDK uses the very same resolved worker and model release.
    sdk = host.parent / "examples" / "stream_input"
    direct = subprocess.run([sdk, deployment, plan_id, "--reuse"],
                            input="".join(json.dumps(x)+"\n" for x in jobs),
                            text=True, stdout=subprocess.PIPE, env=env, timeout=180, check=True)
    for row, job, image in zip(map(json.loads, direct.stdout.splitlines()), jobs, outputs, strict=True):
        assert bytes(row["ok"]["rgb"]) == image
        assert [s["phase"] for s in row["trace"]] == ["denoise"] * job["input"]["steps"]
    if planned:
        job = dict(jobs[0], input=dict(seed=123, steps=2, trace_tensors=True, trace_state_inputs=True))
        records = subprocess.check_output([host, "run", deployment], input=json.dumps(job)+"\n",
                                          env=dict(env, MUXRT_MEASURE_WORKER_STEPS="1"), text=True, timeout=60)
        steps = json.loads(records)["trace"]
        assert len(steps) == 2
        samples = [step["resources"]["operators"] for step in steps]
        check_samples(nodes, *samples)
        if observations:
            observations.write_text(json.dumps(dict(nodes=nodes, outputs=samples[0], continuation_outputs=samples[1],
                session_mib=info["target"]["session_mib"]["$device"],
                descriptor_sha256=hashlib.sha256((folder/"plugin.json").read_bytes()).hexdigest(),
                worker_sha256=hashlib.sha256((folder/"worker").read_bytes()).hexdigest()), indent=2)+"\n")

        # Both plans remain well-formed for the host. The native worker must
        # reject altered semantics or a reservation below its computed bound.
        for problem in ("DDPM graph or state mismatch", "invalid execution session reservation"):
            bad = json.loads(json.dumps(manifest))
            target = bad["targets"]["cuda"]
            if problem.startswith("DDPM"):
                target["execution_plan"]["tasks"]["diffuse"]["phases"]["denoise"]["nodes"][-1]["inputs"].reverse()
            else:
                target["session_mib"]["$device"] -= 1
            (folder/"muxrt_model.json").write_text(json.dumps(bad))
            reject = subprocess.run([host, "run", deployment], input=json.dumps(job)+"\n",
                                    text=True, env=env, capture_output=True, timeout=60)
            assert problem in reject.stdout+reject.stderr, (reject.stdout+reject.stderr)[:500]
    return outputs


def requests():
    inputs = [dict(seed=123, steps=7),dict(seed=42, steps=5),dict(steps=1,seed=0),
              dict(steps=3, noise=[((i%31)-15)/8 for i in range(3072)]),dict(seed=123,steps=7)]
    return [dict(id=str(i),model="ddpm",task="diffuse",input=x,trace=True) for i,x in enumerate(inputs)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host","checkpoint","baseline","planned"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--observations", type=Path)
    args = parser.parse_args()
    jobs = requests()
    with tempfile.TemporaryDirectory() as tmp:
        old, new = [run(args.host,args.checkpoint.resolve(),package,Path(tmp)/str(i),jobs,bool(i),args.observations)
                    for i,package in enumerate([args.baseline,args.planned])]
        assert old == new and new[0] == new[-1] and len(set(new)) == 4
        print(json.dumps([dict(id=j["id"],steps=j["input"]["steps"],sha256=hashlib.sha256(y).hexdigest())
                          for j,y in zip(jobs,new,strict=True)],indent=2))


if __name__ == "__main__":
    main()
