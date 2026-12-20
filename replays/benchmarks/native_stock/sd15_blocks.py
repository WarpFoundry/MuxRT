"""Check SD 1.5 scheduling boundaries, pixel equivalence and workspace admission."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def replay(host, model, plugin, root):
    package = root/"package"
    package.mkdir(parents=True)
    for name in ("worker", "plugin.json"):
        shutil.copy2(plugin/name, package/name)
    info = json.loads(subprocess.check_output([package/"worker", "--inspect", model, package/"plugin.json"]))
    for name in info["files"]:
        (package/name).parent.mkdir(exist_ok=True, parents=True)
        (package/name).symlink_to(model/name)
    manifest = dict(abi=1, model="sd15", tasks=["text-to-image"], files=info["files"]+["plugin.json", "worker"],
                    targets=dict(cuda=dict(info["target"], native_worker="worker")))
    (package/"muxrt_model.json").write_text(json.dumps(manifest))
    deploy = root/"deploy.json"
    deploy.write_text(json.dumps(dict(models=[dict(device="gpu", path="package", prewarm=False)])))
    common = dict(prompt="a lighthouse on a rocky coast", steps=2, seed=193)
    jobs = [dict(id=name, task="text-to-image", model="sd15", trace=True, input=dict(common, **options))
            for name, options in (("whole", {}), ("single", dict(cooperative=True)),
                                  ("sliced", dict(cooperative=True, slice_ms=8)))]
    env = dict(os.environ, MUXRT_CACHE=str(root/"cache"))
    raw = subprocess.check_output([host, "run", deploy], text=True, env=env, timeout=180,
                                  input="".join(json.dumps(job)+"\n" for job in jobs))
    results = {row["id"]: row for row in map(json.loads, raw.splitlines())}
    digests = set()
    counts = {}
    for job in jobs:
        mode = job["id"]
        row = results[mode]
        output = row["ok"]
        assert output["width"] == output["height"] == 512 and len(output["rgb"]) == 512*512*3
        digests.add(hashlib.sha256(bytes(output["rgb"])).hexdigest())
        expanded = []
        for step in row["trace"]:
            phase = step["phase"]
            work = step["work"]
            if phase in ("unet_block", "vae_block"):
                assert work["unit"] == "blocks" and 1 <= work["count"] <= 20
                if mode == "single":
                    assert work["count"] == 1
            else:
                assert work == dict(unit="steps", count=1)
            expanded.extend([phase]*work["count"])
        unet = ["unet_block"]*20 if mode != "whole" else []
        vae = ["vae_block"]*13 if mode != "whole" else []
        assert expanded == ["condition"]+(unet+["denoise"])*common["steps"]+vae+["decode_image"]
        counts[mode] = len(row["trace"])
    assert len(digests) == 1
    return dict(rgb_sha256=digests.pop(), turns=counts, resident_mib=info["target"]["resident_mib"]["$device"])


def reject_unknown_topology(model, plugin, root):
    # Only the config copies can change. Do not copy checkpoint weights.
    for part in ("unet", "vae"):
        (root/part).mkdir()
        weight = "diffusion_pytorch_model.fp16.safetensors"
        (root/part/weight).symlink_to(model/part/weight)
        shutil.copyfile(model/part/"config.json", root/part/"config.json")
    for part in ("text_encoder", "scheduler", "tokenizer"):
        (root/part).symlink_to(model/part, target_is_directory=True)
    for part, expected in (("unet", "UNet"), ("vae", "VAE")):
        path = root/part/"config.json"
        config = json.loads(path.read_bytes())
        config["up_block_types"][0] = "unknown"
        path.write_text(json.dumps(config))
        result = subprocess.run([plugin/"worker", "--inspect", root, plugin/"plugin.json"],
                                text=True, capture_output=True, timeout=30)
        assert result.returncode and f"unsupported {expected} topology" in result.stderr, result.stderr
        shutil.copyfile(model/part/"config.json", path)

    for index, change in ((2, {"channels": 513}), (4, {"op": "attention"}),
                          (5, {"name": "decoder.mid_block.resnets.1"}), (-1, {"op": "conv"})):
        descriptor = json.loads((plugin/"plugin.json").read_bytes())
        descriptor["vae"]["blocks"][index].update(change)
        path = root/"bad.json"
        path.write_text(json.dumps(descriptor))
        result = subprocess.run([plugin/"worker", "--inspect", root, path],
                                text=True, capture_output=True, timeout=30)
        assert result.returncode and "VAE" in result.stderr, result.stderr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "checkpoint", "control", "candidate"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        reject_unknown_topology(args.checkpoint.resolve(), args.candidate, Path(tmp))
        results = {}
        for name in ("control", "candidate"):
            with tempfile.TemporaryDirectory(dir=tmp) as root:
                results[name] = replay(args.host, args.checkpoint.resolve(), getattr(args, name), Path(root))
        assert results["candidate"]["rgb_sha256"] == results["control"]["rgb_sha256"]
        assert results["candidate"]["resident_mib"] <= results["control"]["resident_mib"]
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
