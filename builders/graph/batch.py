"""Verify a graph-batch-v1 recommendation against local deployment packages."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inspect(folder, *, requested=None):
    package = folder/"package"
    desc = json.loads((package/"muxrt_model.json").read_bytes())
    target = desc["targets"]["cuda"]
    width = target.pop("max_sessions")
    if type(width) is not int or not 1 <= width <= 8:
        raise ValueError("invalid batch width")
    if requested is not None and width != requested:
        return width, None
    if target["native_worker"] != "worker" or desc["files"] != ["weights.bin", "worker"]:
        raise ValueError("unexpected graph artifacts")
    memory = target["session_mib"]["$device"]
    if type(memory) is not int or memory < 1:
        raise ValueError("invalid session reservation")
    if width == 1:
        if "step_batch" in target or "open_batch" in target:
            raise ValueError("unexpected serial batch settings")
    else:
        if target.pop("open_batch") != ["forward"] or digest(target.pop("step_batch")) != digest({"forward": width}):
            raise ValueError("inconsistent batch policy")
    if json.loads((folder/"deploy.json").read_bytes()) != dict(
            models=[dict(device="gpu", path="package", prewarm=False)]):
        raise ValueError("expected local graph deployment")
    return width, dict(graph_sha256=digest(desc), worker_sha256=sha(package/"worker"),
                       weights_sha256=sha(package/"weights.bin"),
                       session_mib=memory)


def hardware():
    devices = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap",
                                       "--format=csv,noheader"], text=True).splitlines()
    if len(devices) != 1 or not devices[0].strip():
        raise ValueError("expected one local NVIDIA GPU")
    return devices[0]


def select(policy, host, folders, budget):
    """Return a measured deployment only after checking local constraints."""
    if not isinstance(policy, dict) or policy.get("schema") != "graph-batch-v1":
        raise ValueError("unsupported batch policy")
    width = policy["batch_size"]
    total = policy["total_session_mib"]
    ceiling = policy["max_session_mib"]
    if (any(type(x) is not int or x < 1 for x in (width, total, ceiling, budget))
            or width > 8 or total > min(ceiling, budget)):
        raise ValueError("invalid batch size or session budget")
    if policy["host_sha256"] != sha(host) or policy["hardware"] != hardware():
        raise ValueError("host or device differs from replay")
    chosen = None
    for folder in folders:
        actual, identity = inspect(folder, requested=width)
        if width != actual:
            continue
        if chosen is not None:
            raise ValueError("duplicate batch width")
        if identity.pop("session_mib")*width != total:
            raise ValueError("session reservation differs from replay")
        if any(policy[k] != value for k, value in identity.items()):
            raise ValueError("graph, worker or weights differ from replay")
        chosen = folder/"deploy.json"
    if chosen is None:
        raise ValueError("selected width unavailable")
    return chosen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("host", type=Path)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--max-session-mib", type=int, required=True)
    args = parser.parse_args()
    try:
        print(select(json.loads(args.policy.read_bytes()), args.host, args.folders, args.max_session_mib))
    except (KeyError, ValueError, TypeError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
