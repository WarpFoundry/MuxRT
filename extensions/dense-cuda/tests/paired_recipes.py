"""Run both installed Qwen3-4B recipes offline from a single release."""
from argparse import ArgumentParser
import json
import os
import shutil
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def check(root, bf16, nvfp4, store):
    # Reuse local data by digest. The CLI checks each file against the
    # installed recipe before it discovers the checkpoint plugin.
    objects = store/"objects"
    objects.mkdir()
    # A current archive carries its own driver probe. Allow the legacy
    # command fallback only when testing an older distribution.
    if not (root/"bin/muxrt-cuda-probe").is_file():
        for tool in ("nvidia-smi", "timeout", "sh", "awk", "grep"):
            (store/tool).symlink_to(shutil.which(tool) or "/usr/bin/"+tool)
    env = dict(os.environ, MUXRT_CACHE=str(store), PATH=str(store))
    for key in ("MUXRT_MODEL_SOURCE", "MUXRT_MODEL_PLUGINS"):
        env.pop(key, None)
    for mode, model in (("bf16", bf16), ("nvfp4", nvfp4)):
        name = "qwen3-4b-"+mode
        recipe = json.loads((root/"plugins/recipes"/(name+".json")).read_bytes())
        for filename, digest in recipe["files"].items():
            path = objects/(digest+"-r")
            if not path.exists():
                path.symlink_to((model/filename).resolve(strict=True))
        reply = subprocess.check_output([root/"bin/muxrt", "chat", "@"+name,
                                         "What is 2 + 3? Answer with one digit.", "16"],
                                        text=True, env=env, timeout=120).strip()
        if reply != "5":
            raise ValueError(f"{mode} returned {reply!r}")
        print(name, reply)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("root", "bf16", "nvfp4"):
        parser.add_argument(key, type=Path)
    with TemporaryDirectory() as folder:
        check(**vars(parser.parse_args()), store=Path(folder))
