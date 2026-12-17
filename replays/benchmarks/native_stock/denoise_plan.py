"""Verify a native iterative plan against an independently built baseline worker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def run(host, checkpoint, package, work, jobs, planned):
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
    assert bool(catalog["plans"][0].get("execution_plan")) == planned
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
    direct = subprocess.run([sdk, deployment, catalog["plans"][0]["id"], "--reuse"],
                            input="".join(json.dumps(x)+"\n" for x in jobs),
                            text=True, stdout=subprocess.PIPE, env=env, timeout=180, check=True)
    for row, job, image in zip(map(json.loads, direct.stdout.splitlines()), jobs, outputs, strict=True):
        assert bytes(row["ok"]["rgb"]) == image
        assert [s["phase"] for s in row["trace"]] == ["denoise"] * job["input"]["steps"]
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host","checkpoint","baseline","planned"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    inputs = [dict(seed=123, steps=7),dict(seed=42, steps=5),dict(steps=1,seed=0),
              dict(steps=3, noise=[((i%31)-15)/8 for i in range(3072)]),dict(seed=123,steps=7)]
    jobs = [dict(id=str(i),model="ddpm",task="diffuse",input=x,trace=True) for i,x in enumerate(inputs)]
    with tempfile.TemporaryDirectory() as tmp:
        old, new = [run(args.host,args.checkpoint.resolve(),package,Path(tmp)/str(i),jobs,bool(i))
                    for i,package in enumerate([args.baseline,args.planned])]
        assert old == new and new[0] == new[-1] and len(set(new)) == 4
        print(json.dumps([dict(id=j["id"],steps=j["input"]["steps"],sha256=hashlib.sha256(y).hexdigest())
                          for j,y in zip(jobs,new,strict=True)],indent=2))


if __name__ == "__main__":
    main()
