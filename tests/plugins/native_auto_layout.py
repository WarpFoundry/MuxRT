"""Run isolated and co-resident Qwen3-4B on a free 16 GiB SM120 card."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def run(binary, path, expected, order):
    catalog = json.loads(subprocess.check_output([binary, "resolve", path]))
    selected = {}
    for plan in catalog["plans"]:
        device, = plan["compute"]
        layout = plan["options"].get("muxrt_resident_layout")
        selected[plan["model"]] = (layout, plan["resident_mib"][device], plan["work_mib"][device])
    if selected != expected:
        raise ValueError(f"unexpected capacity or layout on this device: {selected}")
    # Execute the very snapshot we checked. The host still validates free memory at launch.
    resolved = path.with_suffix(".resolved.json")
    resolved.write_text(json.dumps(catalog))
    results = []
    with subprocess.Popen([binary, "run", resolved], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as proc:
        for seq, model in enumerate(order):
            jobs = [dict(id=str(seq*2+i), model=model, task="generate", trace=True,
                         input=dict(input_ids=[1, 2, 3, 4+i], max_new_tokens=16)) for i in range(2)]
            print(json.dumps(jobs), file=proc.stdin, flush=True)
            replies = sorted([json.loads(proc.stdout.readline()) for _ in jobs], key=lambda r: r["id"])
            outputs = []
            for job, reply in zip(jobs, replies, strict=True):
                if reply.get("id") != job["id"] or "ok" not in reply:
                    raise ValueError(f"failed request: {reply}")
                tokens = reply["ok"]["token_ids"]
                if len(tokens) != 16 or [t["batch_width"] for t in reply["trace"][-15:]] != [2]*15:
                    raise ValueError("expected 15 paired decode steps")
                outputs.append(tokens)
            results.append(outputs)
        proc.stdin.close()
        if proc.wait(timeout=60):
            raise RuntimeError("model service failed")
    return results


def verify(binary, bf16, nvfp4):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        a, b = bf16.name, nvfp4.name
        for path, name in ((bf16, "bf"), (nvfp4, "fp")):
            subprocess.run([binary, "import", path, root/name], check=True, stdout=subprocess.DEVNULL)
        full = ("projection-cache-36", 13820, 16)
        half = ("gate-cache-18", 9864, 16)
        fp = ("fp4-all", 6272, 16)
        small = ("fp4-qkv-striped", 5310, 16)
        first, = run(binary, root/"bf/deploy.json", {a: full}, [a])
        second, = run(binary, root/"fp/deploy.json", {b: fp}, [b])
        mixed = root/"mixed.json"
        # Fix the joint budget at the two expected grants so a larger
        # physical pool cannot add intermediate gate layers.
        isolated = json.loads((root/"bf/deploy.resolved.json").read_text())
        domain, = isolated["plans"][0]["compute"]
        joint_limit = sum(half[1:]) + sum(small[1:])
        mixed.write_text(json.dumps(dict(memory_limits_mib={domain: joint_limit}, models=[
            dict(path=name+"/package", device="gpu", prewarm=False) for name in ("bf", "fp")
        ])))
        outputs = run(binary, mixed, {a: half, b: small}, [a, b, a, b])
        if outputs != [first, second, first, second]:
            raise ValueError("co-residency changed generated tokens")
        return dict(version=subprocess.check_output([binary, "--version"], text=True).strip(),
                    worker=sha256((root/"bf/package/worker").read_bytes()).hexdigest(),
                    isolated={a: full, b: fp}, mixed={a: half, b: small}, tokens=outputs)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("binary", "bf16", "nvfp4"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.binary, args.bf16, args.nvfp4), indent=2))
