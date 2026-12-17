"""Verify a native generation plan against an independently built baseline worker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def budget_probe(worker, plan, job, expected):
    # A generous slice isolates host crossings from competing-model handoffs.
    counts = {}
    with subprocess.Popen([worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def call(**command):
            print(json.dumps(command), file=proc.stdin, flush=True)
            reply = json.loads(proc.stdout.readline())
            assert "ok" in reply, reply
            return reply["ok"]

        domain = plan["compute"][0]
        call(op="prepare_fixed_pool", domain=domain, peak_mib=plan["resident_mib"][domain],
             outside_pool_mib=plan["fixed_memory"]["outside_pool_mib"])
        call(op="load", plan=dict(plan, options=dict(plan["options"], entry=str(worker))))
        for policy in (1, "auto", None):
            request = dict(job, input=job["input"].copy())
            if policy is not None:
                request["input"]["decode_steps"] = policy
            result = call(op="open_tick", request=request, budget_ms=1000)
            assert result["phase"] == "prefill" and result["tokens"] == 1
            turns = []
            while "output" not in result:
                result = call(op="tick", id=job["id"], budget_ms=1000)
                assert result["phase"] == "decode" and 1 <= result["tokens"] <= 8, result
                turns.append(result["tokens"])
                assert len(turns) < len(expected)
            assert result["output"]["token_ids"] == expected and sum(turns) == len(expected)-1
            counts[str(policy or "default")] = turns
    assert counts["default"] == counts["auto" if "execution_plan" in plan else "1"]
    return counts


def run(host, checkpoint, package, work, jobs, planned, paged):
    folder = work / "package"
    folder.mkdir(parents=True)
    for name in ["worker", "plugin.json"]:
        shutil.copy2(package / name, folder / name)
    descriptor = folder / "plugin.json"
    config = json.loads(descriptor.read_text())
    config["kv_dtype"] = "BF16"
    if paged:
        config.update(paged_activation_dtype="BF16", paged_logits_dtype="BF16")
    descriptor.write_text(json.dumps(config))
    inspect = subprocess.check_output([folder / "worker", "--inspect", checkpoint, folder / "plugin.json"])
    info = json.loads(inspect)
    for name in info["files"]:
        (folder / name).symlink_to(checkpoint / name)
    manifest = dict(abi=1, files=info["files"] + ["plugin.json", "worker"], tasks=["generate"],
                    model="dense", targets={"cuda": dict(info["target"], native_worker="worker")})
    (folder / "muxrt_model.json").write_text(json.dumps(manifest))
    deployment = work / "deploy.json"
    deployment.write_text(json.dumps(dict(models=[dict(path="package", device="gpu", prewarm=False)])))
    env = {**os.environ, "MUXRT_CACHE": str(work / "cache"), "MUXRT_POLICY": "round-robin"}
    catalog = json.loads(subprocess.check_output([host, "resolve", deployment], env=env))
    assert bool(catalog["plans"][0].get("execution_plan")) == planned
    p = subprocess.run([host, "run", deployment], input="".join(json.dumps(x) + "\n" for x in jobs),
                       text=True, stdout=subprocess.PIPE, env=env, timeout=180, check=True)
    results = {r["id"]: r for r in map(json.loads, p.stdout.splitlines())}
    if planned:
        group = catalog["plans"][0]["state_spec"]["groups"][0]
        assert group["dtype"] == "bf16" and group["kind"] == "paged_kv"
    sdk = host.parent / "examples" / "stream_input"
    direct = subprocess.run([sdk, deployment, catalog["plans"][0]["id"], "--reuse"],
                            input="".join(json.dumps(x) + "\n" for x in jobs),
                            text=True, stdout=subprocess.PIPE, env=env, timeout=180, check=True)
    outputs = []
    for job, other in zip(jobs, map(json.loads, direct.stdout.splitlines()), strict=True):
        row = results[job["id"]]
        assert "ok" in row and "ok" in other, (row, other)
        ids = row["ok"]["token_ids"]
        assert ids == other["ok"]["token_ids"] and len(ids) == job["input"]["max_new_tokens"]
        prompt = len(job["input"]["input_ids"])
        for item in (row, other):
            trace = item["trace"]
            assert trace[-1]["resources"]["cached_tokens"] == prompt + len(ids) - 1, trace
        for phase, count in (("prefill", prompt), ("decode", len(ids)-1)):
            steps = [s for s in row["trace"] if s["phase"] == phase]
            assert sum(s["work"]["count"] for s in steps) == count, steps
        outputs.append(ids)
    turns = budget_probe(folder / "worker", catalog["plans"][0], jobs[1], outputs[1])
    print(json.dumps(dict(planned=planned, decode_tokens_per_turn=turns)))
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "checkpoint", "baseline", "planned"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--paged-activations", action="store_true")
    args = parser.parse_args()
    jobs = []
    for i, (length, count, opts) in enumerate([
        (1, 1, {}), (19, 12, {}), (129, 11, dict(prefill_chunk=64)),
        (257, 8, dict(decode_steps=1)), (513, 9, dict(decode_steps="auto")),
    ]):
        tokens = [(j*13+7) % 1000 for j in range(length)]
        request = dict(input_ids=tokens, max_new_tokens=count, **opts)
        jobs.append(dict(id=str(i), model="dense", task="generate", input=request, trace=True))
    with tempfile.TemporaryDirectory() as tmp:
        old, new = [run(args.host, args.checkpoint.resolve(), package, Path(tmp)/str(i), jobs, bool(i), args.paged_activations)
                    for i, package in enumerate([args.baseline, args.planned])]
        assert old == new, (old, new)
        print(json.dumps(dict(requests=len(jobs), tokens=sum(map(len, new)),
                              sha256=hashlib.sha256(json.dumps(new).encode()).hexdigest())))


if __name__ == "__main__":
    main()
