"""Time live release-status queries for plans sharing or separating their model files."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from tests.integration.service import call
from tests.runtime.package_checkpoints import serve


def replay(binaries, count, groups, repeats):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        releases = []
        for group in range(groups):
            release = {}
            for index in range(16):
                name = f"file-{group}-{index}"
                source = root / name
                source.write_bytes(name.encode())
                release[f"role-{index}"] = dict(source=name, sha256=sha256(name.encode()).hexdigest())
            releases.append(release)
        plans = [dict(id=f"profile-{i}", model="edge-model", tasks=["project"], plugin="worker",
                      compute=["cpu:0"], release=releases[i % groups], resident_mib={},
                      work_mib={}, session_mib={}) for i in range(count)]
        config = dict(version=1, devices={"cpu:0": 16}, plugins={"worker": dict(program="unused")},
                      plans=plans, prewarm=[], live_probe=False)
        env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))
        rows = []
        for arm in ("before", "after", "after", "before"):
            samples = []
            with serve(root, config, env, binary=binaries[arm]) as sock:
                def observe(available):
                    start = perf_counter_ns()
                    snapshot = call(sock, {"instances": True})["instances"]
                    elapsed_us = (perf_counter_ns() - start) / 1000
                    assert len(snapshot) == count
                    for i, plan in enumerate(plans):
                        want = "local" if available or i % groups else "unavailable"
                        assert snapshot[plan["id"]]["artifact_availability"] == want
                    return elapsed_us

                missing = root / "file-0-0"
                missing.unlink()
                observe(False)
                missing.write_bytes(missing.name.encode())
                observe(True)
                for _ in range(repeats):
                    samples.append(observe(True))
            rows.append(dict(arm=arm, samples_us=samples))
        return dict(plans=count, releases=groups, files_per_release=16, starts=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("before", "after", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    binaries = {arm: getattr(args, arm).resolve() for arm in ("before", "after")}
    result = dict(controllers={arm: sha256(path.read_bytes()).hexdigest() for arm, path in binaries.items()},
                  cases=[replay(binaries, count, groups, 40) for count, groups in ((1, 1), (64, 1), (64, 64))])
    args.output.write_text(json.dumps(result) + "\n")
