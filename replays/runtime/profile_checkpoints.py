"""Move a live diffusion session between profiles of a single external model package."""

import argparse
import json
import os
from pathlib import Path
import pprint
import shutil
import subprocess
import sys
import tempfile

from tests.harness.package_checkpoints import job
from tests.harness.service import ROOT

sys.path[:0] = [str(ROOT / "src/platform/python"), str(ROOT / "src")]
from runtime.model_package import definition


def replay(python):
    source = ROOT / "src/products/muxrt/examples/latent_denoiser"
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        package = folder / "package"
        package.mkdir()
        shutil.copyfile(source / "muxrt_model.py", package / "sampler.py")
        shutil.copyfile(source / "weights.bin", package / "weights.bin")
        spec = definition((package / "sampler.py").read_bytes())
        spec["files"].append("sampler.py")
        profiles = ["private-a", "private-b", "portable-a", "portable-b"]
        spec["targets"]["cuda"] = [
            dict(spec["targets"]["cuda"], profile=p) for p in profiles
        ]
        (package / "muxrt_model.py").write_text(
            "MUXRT_MODEL = "
            + pprint.pformat(spec)
            + """
from .sampler import load_model as make_sampler

def load_model(context):
    sampler = make_sampler(context)
    if context["plan"]["profile"].startswith("portable-"):
        sampler.checkpoint_compatibility = "latent-xy-v1"
    return sampler
"""
        )
        catalog = folder / "catalog.json"
        catalog.write_bytes(
            subprocess.check_output(
                [
                    sys.executable,
                    ROOT / "src/products/muxrt/tools/catalog.py",
                    package,
                    "--gpu-only",
                    "--python",
                    python,
                ]
            )
        )
        plans = {p["profile"]: p for p in json.loads(catalog.read_text())["plans"]}
        (revision,) = {p["options"]["revision"] for p in plans.values()}
        (device,) = {p["compute"][0] for p in plans.values()}
        request = folder / "job.json"
        request.write_text(json.dumps(dict(job("transfer"), task="sample-latent")))

        def transfer(a, b, *options):
            result = json.loads(
                subprocess.check_output(
                    [
                        ROOT / "target/release/examples/relocate",
                        catalog,
                        plans[a]["id"],
                        plans[b]["id"],
                        request,
                        *options,
                    ],
                    env=os.environ | {"MUXRT_CACHE": str(folder / "cache")},
                    timeout=120,
                )
            )
            assert result["equal"]
            return result

        private = transfer("private-a", "private-b", "--check-snapshot-refusal")
        portable = transfer("portable-a", "portable-b")
        assert portable["transfer"]["snapshot"]["payload_bytes"] == 10
        return dict(
            device=device, revision=revision, private=private, portable=portable
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("python", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(replay(args.python.resolve()), indent=2) + "\n")
