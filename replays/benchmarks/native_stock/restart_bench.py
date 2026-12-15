"""Restart both engines in opposite orders, one GPU owner at a time."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns


def run(binary, reference, model, out):
    out.mkdir(parents=True, exist_ok=False)
    history = []
    for i, engine in enumerate(("native", "vllm", "vllm", "native")):
        tag = f"{i}-{engine}"
        data = out/(tag+".json")
        exe = binary if engine == "native" else reference
        cmd = [sys.executable, Path(__file__).with_name("phase_bench.py"), engine, exe,
               model, data, "--pairs", "--repeats", "3", "--audit-config"]
        if engine == "vllm":
            cmd.extend(["--vllm-block-size", "16", "--vllm-bf16-reduction", "observe",
                        "--vllm-dtype", "bfloat16", "--vllm-kv-mib", "288"])
        start = monotonic_ns()
        with subprocess.Popen(cmd) as proc:
            if proc.wait():
                raise RuntimeError(f"{tag} failed")
        history.append(dict(tag=tag, pid=proc.pid, start_ns=start, finish_ns=monotonic_ns()))
        with (out/(tag+".json.gz")).open("xb") as stream:
            stream.write(gzip.compress(data.read_bytes(), mtime=0))
        data.unlink()
    (out/"order.json").write_text(json.dumps(history, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "reference", "model", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
