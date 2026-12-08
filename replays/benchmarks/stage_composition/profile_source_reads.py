"""Compare two startup probes in the same interpreter and installed plugin tree."""

import argparse
import builtins
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
INSTALLED = ROOT / "src/platform/python/runtime/python_identity.py"


def load(path):
    namespace = {"__file__": str(INSTALLED), "__name__": "profile_probe"}
    exec(compile(path.read_bytes(), str(INSTALLED), "exec"), namespace)
    return namespace["identity"]


def trial(probe):
    # The production probe runs once in its own interpreter.
    with patch.object(sys, "path", sys.path.copy()):
        start = perf_counter_ns()
        identity = probe()
        elapsed = (perf_counter_ns() - start) / 1e6
    encoded = json.dumps(identity, sort_keys=True).encode()
    return elapsed, sha256(encoded).hexdigest(), len(identity["python_modules"])


def compare(paths):
    probes = {arm: load(path) for arm, path in paths.items()}
    result = {}
    profiles = {
        "managed": [],
        "speculative": ["plugins.llm.decoding.dspark", "plugins.devices.cuda.device_plugin"],
        "staged": ["plugins.llm.decoding.dflash_block", "runtime.cooperation", "runtime.worker_frames"],
    }
    for label, modules in profiles.items():
        row = result[label] = {}
        env = dict(MUXRT_PROFILE_ADAPTERS=json.dumps(modules), MUXRT_PROFILE_MODULES="[]")
        with patch.dict(os.environ, env):
            for arm, probe in probes.items():
                reads = Counter()
                original = builtins.open

                def count(path, *args, **kwargs):
                    reads[str(path)] += 1
                    return original(path, *args, **kwargs)

                with patch("builtins.open", count):
                    _, digest, size = trial(probe)
                row[arm] = dict(identity_sha256=digest, modules=size, source_reads=sum(reads.values()),
                                distinct_files=len(reads), ms=[])
            assert row["control"]["identity_sha256"] == row["candidate"]["identity_sha256"]
            for _ in range(12):
                for arm in ("control", "candidate", "candidate", "control"):
                    elapsed, digest, _ = trial(probes[arm])
                    assert digest == row[arm]["identity_sha256"]
                    row[arm]["ms"].append(elapsed)
    return dict(cpu_affinity=sorted(os.sched_getaffinity(0)),
                sources={arm: sha256(p.read_bytes()).hexdigest() for arm, p in paths.items()},
                profiles=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("control", "candidate", "output"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    sys.dont_write_bytecode = True
    args.output.write_text(json.dumps(compare(dict(control=args.control, candidate=args.candidate)), indent=2) + "\n")
