"""Measure distinct trial weight files below each fresh build directory."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def weight_bytes(root):
    sizes = {}
    for base, _, names in os.walk(root):
        if "weights.bin" in names:
            try:
                stat = (Path(base)/"weights.bin").stat()
            except FileNotFoundError:
                continue  # Staging and publication rename directories.
            sizes[stat.st_dev, stat.st_ino] = stat.st_size
    return sum(sizes.values())


def measure(work, host, workload, tag):
    root = work/f"{workload}-{tag}"
    root.mkdir()
    pair = root/"pair"
    first, second = ("onnx", "pt2") if workload == "smol" else ("pt2", "onnx")
    source = work/f"{workload}-exports"
    command = [work/tag, "decoder-v1", "--muxrt", host, "--graph", source/f"decoder.{first}",
               "--peer-graph", source/f"decoder.{second}", "--prefill-rows", "128",
               "--stream-turns", "16", "--max-session-mib", "128", "--no-fusion",
               "--compact-diagnostics", "--measure-plans", work/"screen.json",
               work/"holdout.json", "--output", pair]
    samples = []
    start = time.monotonic()
    with (root/"log").open("w") as log, subprocess.Popen(command, stdout=log, stderr=log) as proc:
        while proc.poll() is None:
            samples.append(weight_bytes(root))
            time.sleep(.05)
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, command)
    paths = [pair/f/"package/weights.bin" for f in ("onnx", "pt2")]
    if paths[0].samefile(paths[1]) or any(p.stat().st_nlink != 1 for p in paths):
        raise ValueError("published weights must be independent")
    report = dict(seconds=time.monotonic()-start, peak_bytes=max(samples),
                  final_bytes=sum(p.stat().st_size for p in paths), samples=len(samples), first=first)
    print(workload, tag, report, flush=True)
    (root/"usage.json").write_text(json.dumps(report))


if __name__ == "__main__":
    work, host = map(Path, sys.argv[1:])
    for workload in ("smol", "qwen"):
        for tag in ("previous", "axonmill"):
            measure(work, host, workload, tag)
