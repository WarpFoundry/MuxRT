"""Shared input schedule and identity for asynchronous arrivals."""
from hashlib import file_digest, sha256
import json
import subprocess

from length_panel import prepare
from phase_bench import gpu_fingerprint


def inputs(tokenizer):
    rows = prepare(tokenizer)["rows"]
    return [rows[i]["tokens"] for i in (11, 10)]


def schedule(model, quality):
    if quality:
        import sequence_panel
        import warehouse
        short = sequence_panel.prepare(model, warehouse.PROFILE)["rows"]
        long = warehouse.prepare(model)["rows"]
        return [[(a["tokens"], 64), (b["tokens"], 64)] for a,b in zip(short, long*2, strict=True)]
    prompts = inputs(sha256((model/"tokenizer.json").read_bytes()).hexdigest())
    return [[(prompts[0], 48), (prompts[1], 8)]]*5


def schedule_digest(panel):
    return sha256(json.dumps(panel, separators=(",", ":")).encode()).hexdigest()


def identity(model):
    files = {}
    for path in sorted(model.iterdir()):
        if path.name.endswith((".safetensors", ".json")):
            with path.open("rb") as stream:
                files[path.name] = file_digest(stream, "sha256").hexdigest()
    device, = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
        text=True).strip().splitlines()
    return dict(files=files, gpu=[gpu_fingerprint(device)])
