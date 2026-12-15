"""Audit the common model files and resident BF16 weight floor before timing."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def audit(catalog, models):
    fingerprints = {}
    plans = json.loads(catalog.read_text())["plans"]
    for model in ("Qwen3-4B", "whisper-tiny"):
        plan, = [p for p in plans if p["model"] == model]
        shards = {}
        for name, item in plan["release"].items():
            if not name.endswith(".safetensors"):
                continue
            path = models/model/name
            if not path.samefile(catalog.parent/item["source"]):
                raise ValueError("use packages imported from the measured model files")
            with path.open("rb") as stream:
                metadata = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
                stream.seek(0)
                digest = sha256()
                while chunk := stream.read(4 << 20):
                    digest.update(chunk)
            if digest.hexdigest() != item["sha256"]:
                raise ValueError("checkpoint hash mismatch")
            metadata.pop("__metadata__", None)
            if model == "Qwen3-4B" and ("lm_head.weight" in metadata or
                                       any(t["dtype"] != "BF16" for t in metadata.values())):
                raise ValueError("expected tied BF16 Qwen3 checkpoint")
            size = sum(t["data_offsets"][1]-t["data_offsets"][0] for t in metadata.values())
            shards[name] = dict(tensor_bytes=size, sha256=digest.hexdigest())
        if not shards:
            raise ValueError("missing weights")
        fingerprints[model] = shards
    return fingerprints


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), indent=2))
