"""Verify native rejection and materialization counts for a nearest-view comparison."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import tempfile

from .denoise_batch import matched_plans


def check(control, candidate):
    _, metadata = matched_plans([control, candidate])
    package = candidate/"package"
    original = json.loads((control/"package/plugin.json").read_bytes())["denoiser"]["nodes"]
    config = json.loads((package/"plugin.json").read_bytes())
    nodes = config["denoiser"]["nodes"]
    changed = [i for i, (old, new) in enumerate(zip(original, nodes, strict=True)) if old != new]
    before, after = metadata["physical_nodes"]
    if not changed or before-after != len(changed):
        raise ValueError("expected one removed node per nearest view")
    with tempfile.TemporaryDirectory() as work:
        descriptor = Path(work)/"plugin.json"

        def inspect(data, error=None):
            descriptor.write_text(json.dumps(data))
            proc = subprocess.run([package/"worker", "--inspect", package, descriptor],
                                  capture_output=True, text=True, timeout=30)
            if error is None:
                proc.check_returncode()
            elif proc.returncode == 0 or error not in proc.stderr:
                raise ValueError(f"unexpected inspection result: {proc.stderr}")

        inspect(config)
        for index in changed:
            if original[index]["op"] != "nearest" or nodes[index] != dict(
                    original[index], implementation="nearest_view"):
                raise ValueError("unrelated rewrite")
            reader = next(i for i, node in enumerate(nodes) if index+2 in node["inputs"])
            for patch in (dict(stride=2), dict(kernel=1), dict(inputs=[index+2, index+2])):
                bad = deepcopy(config)
                bad["denoiser"]["nodes"][reader].update(patch)
                inspect(bad, "unsupported nearest view consumer")
        stale = deepcopy(config)
        stale["denoiser"]["scratch_slots"] = json.loads(
            (control/"package/plugin.json").read_bytes())["denoiser"]["scratch_slots"]
        inspect(stale, "scratch assignment count mismatch")
    return dict(removed=[i+2 for i in changed], rejected=3*len(changed)+1,
                physical_nodes=[before, after])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.control, args.candidate)))
