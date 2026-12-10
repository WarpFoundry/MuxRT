#!/usr/bin/env python3
"""Writes program.json for a built strata-q36 step program (ABI 1, format muxrt.step.cuda-so)."""
import argparse
import hashlib
import json
import pathlib
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
BUILDER_VERSION = "1"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def strata_revision(src):
    try:
        rev = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "-C", str(src), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True)
        return rev.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--so", required=True)
    p.add_argument("--strata-src", required=True)
    p.add_argument("--strata-version", required=True)
    p.add_argument("--cuda-arch", required=True)
    p.add_argument("--model-bytes", type=int, default=22853663008)
    p.add_argument("--model-sha256", default="55983c5a75a1ab969824077b3bb3de4146e82a9234072b48ad4e8f92ad3fe9f1")
    p.add_argument("--ctx", type=int, default=32768)
    p.add_argument("--chunk", type=int, default=0, help="prefill rows per pass; 0 keeps the engine's rule")
    a = p.parse_args()

    out = pathlib.Path(a.out)
    engine = pathlib.Path(a.strata_src) / "engine"
    sources = hashlib.sha256()
    for path in [HERE / "q36_step.cu", HERE / "exports.map", engine / "src/qwen35/q36_engine.cu"]:
        sources.update(path.name.encode() + b"\0" + path.read_bytes())
    sources.update(strata_revision(a.strata_src).encode())
    options = {"ctx": a.ctx, "chunk": a.chunk}
    model = {"family": "qwen35moe", "format": "gguf", "bytes": a.model_bytes, "sha256": a.model_sha256}
    state = {"model": model["sha256"], "ctx": a.ctx, "kv": "engine-native", "abi": 1}
    binary = sha256_file(out / a.so)
    fingerprint = hashlib.sha256(json.dumps({"so": binary, "options": options, "model": model},
                                            sort_keys=True).encode()).hexdigest()
    manifest = {
        "abi": 1, "format": "muxrt.step.cuda-so",
        "builder": "strata-q36", "builder_version": BUILDER_VERSION,
        "fingerprint": "sha256:" + fingerprint,
        "source_digest": "sha256:" + sources.hexdigest(),
        "state_spec_digest": "sha256:" + hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest(),
        "buckets": [1, 4096],
        "files": [a.so],
        "library": a.so,
        "library_digest": binary,
        "options": options,
        "model": model,
        "target": {"device": "cuda", "arch": f"sm_{a.cuda_arch}"},
        "upstream": {"project": "Strata", "version": a.strata_version, "revision": strata_revision(a.strata_src)},
    }
    (out / "program.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(out / "program.json")


if __name__ == "__main__":
    main()
