"""Compare Linux peak RSS and exact descriptors for two installed graph builders."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[3]


def measure(builder, source, checkpoint, template, staged):
    shutil.copyfile(template, staged)
    args = [sys.executable, "-I", "-B", builder, source, checkpoint, staged]
    pid = os.posix_spawn(sys.executable, list(map(str, args)), os.environ)
    _, status, usage = os.wait4(pid, 0)
    if status != 0:
        raise RuntimeError(f"{builder} failed for {source} with status {status}")
    data = staged.read_bytes()
    if data != template.read_bytes():
        raise ValueError(f"{builder} changed the expected descriptor for {source}")
    return usage.ru_maxrss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "candidate", "exports", "ddpm", "sd15"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp)/"plugin.json"
        for name, checkpoint, plugin in (("denoiser", args.ddpm, "ddpm"), ("vae", args.sd15, "sd15")):
            template = ROOT/f"extensions/{plugin}-cuda/plugin.json"
            for fmt in ("onnx", "pt2"):
                source = args.exports/f"{name}.{fmt}"
                rss = {"control": [], "candidate": []}
                for i in range(3):
                    for side in (reversed(rss) if i%2 else rss):
                        rss[side].append(measure(getattr(args, side), source, checkpoint, template, staged))
                results[source.name] = dict(descriptor_sha256=hashlib.sha256(template.read_bytes()).hexdigest(),
                                            peak_kib=rss, median_kib={k: statistics.median(v) for k, v in rss.items()})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
