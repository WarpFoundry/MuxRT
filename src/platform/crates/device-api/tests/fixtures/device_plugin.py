"""A device plugin process for tests: the reference plugin's behaviour over JSON lines."""
import hashlib
import json
import os
import platform
import sys

BUILDER = {"name": "fixture", "version": "1", "source_formats": ["muxrt.reference"],
           "program_format": "muxrt.fixture.program"}


def reply(**message):
    print(json.dumps(message), flush=True)


def build(request):
    source = request["source"]
    with open(source["path"], "rb") as f:
        graph = f.read()
    if "sha256:" + hashlib.sha256(graph).hexdigest() != source["digest"]:
        raise ValueError("source graph does not match its digest")
    out = request["output"]
    with open(os.path.join(out, "graph.json"), "wb") as f:
        f.write(graph)
    files = ["graph.json"]
    buckets = request["buckets"]
    for i, bucket in enumerate(buckets):
        name = f"bucket-{bucket}.json"
        with open(os.path.join(out, name), "w") as f:
            json.dump({"bucket": bucket, "state_spec": request["state_spec"]}, f)
        files.append(name)
        reply(event={"ready": [bucket]})
        reply(event={"progress": (i + 1) / len(buckets), "note": f"bucket {bucket}"})
    manifest = {"abi": 1, "format": BUILDER["program_format"], "builder": BUILDER["name"],
                "builder_version": BUILDER["version"], "fingerprint": request["fingerprint_digest"],
                "source_digest": source["digest"], "state_spec_digest": request["state_spec_digest"],
                "buckets": buckets, "files": files}
    with open(os.path.join(out, "program.json"), "w") as f:
        json.dump(manifest, f)
    return manifest


def main():
    request = json.loads(sys.stdin.readline())
    op = request["op"]
    if op == "hello":
        return {"abi": 1, "id": "fixture", "family": "fixture", "class": "cpu",
                "interfaces": ["fingerprint", "builder", "executor", "operators"],
                "builders": [BUILDER], "program_formats": [BUILDER["program_format"]],
                "operators": [{"contract": "paged_attn@1", "implementation": "fixture_attention",
                               "dtypes": ["float32"], "layouts": ["paged"]}]}
    if op == "discover":
        inventory = request["inventory"]
        inventory.setdefault("devices", []).append({"id": "fixture:0", "family": "fixture"})
        return inventory
    if op == "fingerprint":
        return {"vendor": "muxrt", "arch": platform.machine(), "runtime": "fixture",
                "driver": os.environ.get("FIXTURE_DRIVER", "1")}
    if op == "build":
        return build(request["request"])
    if op == "bind":
        return {"program": "/bin/true", "args": ["--program", request["program"]], "env": {},
                "profile_identity_args": None}
    raise ValueError(f"unknown op {op}")


if __name__ == "__main__":
    try:
        reply(ok=main())
    except Exception as error:  # noqa: BLE001 - every failure goes back to the host
        reply(error=str(error))
