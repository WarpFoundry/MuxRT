"""Check native length routing against a fixed plan on a mixed request burst."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from builders.graph.batch import hardware, sha
from .graph_batch import jobs, outputs


def verify(host, control, routed, policy, lengths):
    if sha(host) != policy["host_sha256"] or hardware() != policy["hardware"]:
        raise ValueError("route replay host or hardware mismatch")
    env = dict(os.environ, PATH="/nonexistent", MUXRT_POLICY="round-robin")
    env.pop("PYTHONPATH", None)
    catalog = json.loads(subprocess.check_output([host, "resolve", routed], env=env, timeout=60))
    profiles = {plan["id"]: plan["profile"] for plan in catalog["plans"]}
    if len(profiles) != 2 or set(profiles.values()) != {"control", "candidate"}:
        raise ValueError("expected two profiles")
    selected = set(policy["lengths"])
    if not selected.issubset(lengths) or not set(lengths)-selected:
        raise ValueError("exercise every selected length and at least one fallback")
    wire = jobs(lengths, 17)
    expected = None
    for deployment in (control, routed):
        raw = subprocess.check_output([host, "run", deployment], input=wire, env=env, timeout=120)
        rows = list(map(json.loads, raw.splitlines()))
        current = outputs(rows, len(lengths), 17)
        if expected is not None and current != expected:
            raise ValueError("routed output differs from control")
        expected = current
    actual = [profiles[row["plan"]] for row in sorted(rows, key=lambda r: int(r["id"]))]
    if actual != ["candidate" if n in selected else "control" for n in lengths]:
        raise ValueError("unexpected native profile")
    return dict(lengths=lengths, profiles=actual, generated=17, output_sha256=expected,
                host_sha256=policy["host_sha256"], hardware=policy["hardware"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "control", "routed", "policy"):
        parser.add_argument(name, type=Path)
    parser.add_argument("lengths", nargs="+", type=int)
    args = parser.parse_args()
    print(json.dumps(verify(args.host, args.control, args.routed,
                            json.loads(args.policy.read_bytes()), args.lengths), indent=2))
