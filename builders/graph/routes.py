"""Package two verified single-session plans with disjoint input-length profiles."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from .batch import decoder_pair, hardware, sha


def package(policy, host, control, candidate, destination, budget):
    lengths = policy["lengths"]
    if (policy["schema"] != "decoder-lengths-v1" or not isinstance(lengths, list) or not lengths
            or any(type(n) is not int or n < 1 for n in lengths) or lengths != sorted(set(lengths))):
        raise ValueError("invalid decoder route lengths")
    if policy["hardware"] != hardware() or policy["host_sha256"] != sha(host):
        raise ValueError("different host or hardware")
    folders = (control, candidate)
    metadata = decoder_pair(folders, max(lengths))
    if any(policy[k] != metadata[k] for k in ("plans_sha256", "logical_sha256", "files_sha256")):
        raise ValueError("decoder route deployment mismatch")
    total = sum(metadata["session_mib"])
    if (any(type(n) is not int for n in (budget, policy["max_session_mib"], policy["total_session_mib"]))
            or policy["session_mib"] != metadata["session_mib"] or total != policy["total_session_mib"]
            or total > min(budget, policy["max_session_mib"])):
        raise ValueError("insufficient or mismatched session reservation")
    if destination.exists():
        raise ValueError("destination already exists")
    manifests = [json.loads((f/"package/muxrt_model.json").read_bytes()) for f in folders]
    profiles, rows = [], []
    for manifest, name, rule in zip(manifests, ("control", "candidate"), ("except", "only"), strict=True):
        target = manifest["targets"]["cuda"]
        if "input_max_items" in target or "profile" in target:
            raise ValueError("expected unrouted decoder targets")
        target.update(profile=name, input_max_items={"forward": {"/token_ids": {rule: lengths}}})
        profiles.append(target)
        rows.append(dict(path="package", device="gpu", profile=name, prewarm=False))
    manifests[0]["targets"]["cuda"] = profiles
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)/"staged"
        root = stage/"package"
        root.mkdir(parents=True)
        for name, expected in metadata["files_sha256"].items():
            shutil.copy2(control/"package"/name, root/name)
            if sha(root/name) != expected:
                raise ValueError("artifact changed during packaging")
        (root/"muxrt_model.json").write_text(json.dumps(manifests[0]))
        (stage/"deploy.json").write_text(json.dumps(dict(models=rows)))
        stage.rename(destination)
    return destination/"deploy.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "host", "control", "candidate", "destination"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--max-session-mib", type=int, required=True)
    args = parser.parse_args()
    try:
        print(package(json.loads(args.policy.read_bytes()), args.host, args.control,
                      args.candidate, args.destination, args.max_session_mib))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
