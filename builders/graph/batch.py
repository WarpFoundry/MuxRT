"""Verify a batch recommendation against local deployment packages."""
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


def inspect_denoiser(folder, *, requested=None):
    package = folder/"package"
    manifest = json.loads((package/"muxrt_model.json").read_bytes())
    target = manifest["targets"]["cuda"]
    config = json.loads((package/"plugin.json").read_bytes())
    width = config.pop("batch_size", 1)
    sessions = target["max_sessions"]
    memory = target["session_mib"]["$device"]
    if (any(type(v) is not int for v in (width, sessions, memory))
            or not 1 <= width <= min(sessions, 8) or sessions > 64 or memory < 1):
        raise ValueError("invalid diffusion session policy")
    if requested is not None and width != requested:
        return width, None
    if (target.pop("step_batch", {}) != ({"diffuse": width} if width > 1 else {})
            or target.pop("open_batch", []) != (["diffuse"] if width > 1 else [])
            or target["native_worker"] != "worker"):
        raise ValueError("inconsistent batch policy")
    inputs = [json.loads((package/name).read_bytes()) for name in ("config.json", "scheduler_config.json")]
    deployment = json.loads((folder/"deploy.json").read_bytes())
    if deployment != dict(models=[dict(device="gpu", path="package", prewarm=False)]):
        raise ValueError("unexpected deployment")
    return width, dict(max_sessions=sessions,
                       session_mib=memory, worker_sha256=sha(package/"worker"),
                       graph_sha256=digest([manifest, config, inputs]),
                       weights_sha256=sha(package/"diffusion_pytorch_model.safetensors"))


def hardware():
    devices = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap",
                                       "--format=csv,noheader"], text=True).splitlines()
    if len(devices) != 1 or not devices[0].strip():
        raise ValueError("expected one local NVIDIA GPU")
    return devices[0]


def select(policy, host, folders, budget):
    """Return a measured deployment only after checking local constraints."""
    schemas = ("graph-batch-v1", "graph-plan-v1", "denoiser-batch-v1", "denoiser-plan-v1")
    if not isinstance(policy, dict) or policy.get("schema") not in schemas:
        raise ValueError("unsupported batch policy")
    width = policy["batch_size"]
    total = policy["total_session_mib"]
    ceiling = policy["max_session_mib"]
    if (any(type(x) is not int or x < 1 for x in (width, total, ceiling, budget))
            or width > 8 or total > min(ceiling, budget)):
        raise ValueError("invalid batch size or session budget")
    if policy["host_sha256"] != sha(host) or policy["hardware"] != hardware():
        raise ValueError("host or device differs from replay")
    by_plan = policy["schema"] in ("graph-plan-v1", "denoiser-plan-v1")
    diffusion = policy["schema"] in ("denoiser-plan-v1", "denoiser-batch-v1")
    if by_plan and not diffusion and width != 1:
        raise ValueError("decoder plan requires a single session")
    read_package = inspect_denoiser if diffusion else inspect
    sessions = policy["max_sessions"] if diffusion else width
    if type(sessions) is not int or not width <= sessions <= 64:
        raise ValueError("invalid admission limit")
    if "required_shared" in policy or "operator_widths" in policy:
        required = policy.get("required_shared")
        peaks = policy.get("operator_widths")
        if (not isinstance(required, list) or not required
                or any(not isinstance(k, str) or not k for k in required)
                or not isinstance(peaks, dict)
                or (not diffusion and any(not k.startswith(("prefill.", "decode.")) or not k.partition(".")[2]
                                          for k in peaks))
                or any(type(v) is not int or not (v == 0 or 2 <= v <= width) for v in peaks.values())
                or any(peaks.get(k) != (width if width > 1 else 0) for k in required)):
            raise ValueError("inconsistent operator coverage")
    chosen = None
    for folder in folders:
        actual, identity = read_package(folder, requested=width)
        if width != actual:
            continue
        if by_plan and identity["graph_sha256"] != policy["graph_sha256"]:
            continue
        if chosen is not None:
            raise ValueError("duplicate selected plan" if by_plan else "duplicate batch width")
        if identity.pop("session_mib")*sessions != total:
            raise ValueError("session reservation differs from replay")
        if any(policy[k] != value for k, value in identity.items()):
            raise ValueError("graph, worker or weights differ from replay")
        chosen = folder/"deploy.json"
    if chosen is None:
        raise ValueError("selected plan unavailable" if by_plan else "selected width unavailable")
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
