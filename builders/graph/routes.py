"""Package two verified decoder plans with explicit input-length routing."""
import argparse
import json
import os
import subprocess
from pathlib import Path
import shutil
import tempfile

from .batch import inspect_pair, sha
from .device import hardware


BATCH_RULES = {"decoder-unanimous-v1": "unanimous", "decoder-attention-v1": "shared_attention"}


def shared_target(targets, lengths, *, rule=None):
    control, candidate = targets
    options = control["worker_options"]
    if "length_route" in options:
        raise ValueError("nested decoder route")
    options["length_route"] = dict(lengths=lengths, prefix=candidate["worker_options"]["graph"]["prefix"],
                                   execution_plan=candidate["execution_plan"])
    if rule:
        options["length_route"]["batch_rule"] = rule
    control["session_mib"]["$device"] = max(t["session_mib"]["$device"] for t in targets)
    return control


def inspect_shared(root, target):
    request = dict(options=target["worker_options"], execution_plan=target["execution_plan"],
                   state_spec=target["state_spec"], max_sessions=target["max_sessions"])
    if target["max_sessions"] > 1:
        request.update(step_batch=target["step_batch"], open_batch=target["open_batch"])
    result = subprocess.run([root/"worker", "--inspect-graph", root], input=json.dumps(request),
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True,
                            text=True, timeout=120)
    if result.returncode:
        raise ValueError(f"shared graph inspection failed: {result.stderr.strip()}")
    info = json.loads(result.stdout)
    route = info.get("length_route", {})
    expected = request["options"]["length_route"]
    if route.get("lengths") != expected["lengths"] or route.get("batch_rule") != expected.get("batch_rule"):
        raise ValueError("worker did not confirm shared routing")
    if max(info["workspace_bytes"], route["workspace_bytes"]) > target["session_mib"]["$device"] << 20:
        raise ValueError("insufficient shared workspace")


def package(policy, host, control, candidate, destination, budget):
    lengths = policy["lengths"]
    rule = BATCH_RULES.get(policy["schema"])
    batched = rule is not None or policy["schema"] == "decoder-shared-batch-v1"
    shared = batched or policy["schema"] == "decoder-shared-lengths-v1"
    if ((not shared and policy["schema"] != "decoder-lengths-v1") or not isinstance(lengths, list) or not lengths
            or any(type(n) is not int or n < 1 for n in lengths) or lengths != sorted(set(lengths))):
        raise ValueError("invalid decoder route lengths")
    if policy["hardware"] != hardware(host) or policy["host_sha256"] != sha(host):
        raise ValueError("different host or hardware")
    folders = (control, candidate)
    metadata, manifests = inspect_pair(folders, max(lengths))
    if any(policy[k] != metadata[k] for k in ("plans_sha256", "logical_sha256", "files_sha256")):
        raise ValueError("decoder route deployment mismatch")
    width = policy.get("batch_size", 1)
    if type(width) is not int or width != metadata["batch_size"] or batched != (width > 1):
        raise ValueError("decoder batch width mismatch")
    total = width * (max if shared else sum)(metadata["session_mib"])
    if (any(type(n) is not int for n in (budget, policy["max_session_mib"], policy["total_session_mib"]))
            or policy["session_mib"] != metadata["session_mib"] or total != policy["total_session_mib"]
            or total > min(budget, policy["max_session_mib"])):
        raise ValueError("insufficient or mismatched session reservation")
    if destination.exists():
        raise ValueError("destination already exists")
    profiles = [manifest["targets"]["cuda"] for manifest in manifests]
    if any("input_max_items" in target or "profile" in target for target in profiles):
        raise ValueError("expected unrouted decoder targets")
    row = dict(path="package", device="gpu", prewarm=False)
    if shared:
        manifests[0]["targets"]["cuda"] = shared_target(profiles, lengths, rule=rule)
        rows = [row]
    else:
        rows = []
        for target, name, rule in zip(profiles, ("control", "candidate"), ("except", "only"), strict=True):
            target.update(profile=name, input_max_items={"forward": {"/token_ids": {rule: lengths}}})
            rows.append(dict(row, profile=name))
        manifests[0]["targets"]["cuda"] = profiles
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)/"staged"
        root = stage/"package"
        root.mkdir(parents=True)
        for name, expected in metadata["files_sha256"].items():
            shutil.copy2(control/"package"/name, root/name)
            if sha(root/name) != expected:
                raise ValueError("artifact changed during packaging")
        if shared:
            inspect_shared(root, profiles[0])
        (root/"muxrt_model.json").write_text(json.dumps(manifests[0]))
        (stage/"deploy.json").write_text(json.dumps(dict(models=rows)))
        stage.rename(destination)
    return destination/"deploy.json"


def main(argv=None, *, host=None):
    prog = "muxrt import --graph --route" if host else None
    parser = argparse.ArgumentParser(prog=prog, description=__doc__, allow_abbrev=False)
    parser.add_argument("policy", type=Path)
    if host is None:
        parser.add_argument("host", type=Path)
    for name in ("control", "candidate", "destination"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--max-session-mib", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        print(package(json.loads(args.policy.read_bytes()), host or args.host, args.control,
                      args.candidate, args.destination, args.max_session_mib))
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
