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


def observe_phase(command, env, job, package, target, destination):
    """Measure two consecutive steps and bind the trace to the sampled artifacts."""
    files = {"descriptor_sha256": package/"plugin.json", "worker_sha256": package/"worker",
             "weights_sha256": package/"diffusion_pytorch_model.safetensors"}

    def revision():
        result = []
        for path in files.values():
            stat = path.stat()
            result.append((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        return result

    if destination:
        before = revision()
    probe = dict(job, input=dict(seed=123, steps=2, trace_tensors=True, trace_state_inputs=True))
    reply = json.loads(subprocess.check_output(command, input=json.dumps(probe)+"\n", text=True,
                       env=dict(env, MUXRT_MEASURE_WORKER_STEPS="1"), timeout=120))
    nodes = target["execution_plan"]["tasks"]["diffuse"]["phases"]["denoise"]["nodes"]
    if "ok" not in reply or [step["phase"] for step in reply["trace"]] != ["denoise", "denoise"]:
        raise ValueError("expected two successful denoising steps")
    first, second = [step["resources"]["operators"] for step in reply["trace"]]
    for node, initial, later in zip(nodes, first, second, strict=True):
        sample = later.copy()
        if "borrowed_state" in sample and node.get("reads") != [sample.pop("borrowed_state")]:
            raise ValueError("invalid borrowed denoiser state")
        if initial["id"] != node["id"] or "borrowed_state" in initial or sample != initial:
            raise ValueError("inconsistent denoiser observations")
    if destination:
        report = dict(nodes=nodes, outputs=first, continuation_outputs=second,
                      session_mib=target["session_mib"]["$device"])
        for key, path in files.items():
            with path.open("rb") as stream:
                report[key] = hashlib.file_digest(stream, "sha256").hexdigest()
        if before != revision():
            raise ValueError("denoiser artifacts changed during measurement")
        with destination.open("x") as stream:
            json.dump(report, stream)
            stream.write("\n")


def run(host, checkpoint, package, work, jobs, planned, observations):
    info, manifest, deployment, env, plan_id = prepare(host, checkpoint, package, work)
    folder = work / "package"
    if planned:
        nodes = info["target"]["execution_plan"]["tasks"]["diffuse"]["phases"]["denoise"]["nodes"]
        assert nodes[0]["reads"] == ["latent"] and nodes[-1]["write"] == "latent"
        kinds = {n["op"].split(".")[0] for n in nodes}
        assert {"gemm", "group_norm", "attention", "advance"} <= kinds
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
        for op, view in (("concat", "channel_view"), ("nearest", "nearest_view")):
            sources = [n for n in logical if n["op"] == op]
            assert sources and sum(n["op"].startswith(op+".") for n in nodes) == sum(
                n.get("implementation") != view for n in sources)
        assert sum(n["op"].startswith("conv3x3.") for n in nodes) == sum(
            n.get("implementation") == "implicit_3x3" for n in logical)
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
        observe_phase([host, "run", deployment], env, jobs[0], folder, info["target"], observations)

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
            reject = subprocess.run([host, "run", deployment], input=json.dumps(jobs[0])+"\n",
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
