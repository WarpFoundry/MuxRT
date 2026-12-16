"""Exercise base target selection with two real workers on a free 16 GiB SM120 GPU."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from native_auto_layout import run


def profiles(binary, model, path, compact_ms):
    subprocess.run([binary, "import", model, path], check=True, stdout=subprocess.DEVNULL)
    manifest = path/"package/muxrt_model.json"
    spec = json.loads(manifest.read_text())
    base = spec["targets"]["cuda"]
    # Turn the worker's own optional layout into an explicit base target.
    # Latency hints exercise ranking and are not hardware measurements.
    layout = base["worker_options"].pop("muxrt_resident_layouts")[-1]
    full = deepcopy(base)
    full["worker_options"]["muxrt_resident_layout"] = layout["id"]
    full["resident_mib"]["$device"] += layout["extra_mib"]
    full.setdefault("requires", []).extend(layout["requires"])
    spec["targets"]["cuda"] = [dict(full, profile="full", step_ms=1),
                               dict(base, profile="compact", step_ms=compact_ms)]
    manifest.write_text(json.dumps(spec))
    return layout["id"], base["resident_mib"]["$device"], full["resident_mib"]["$device"]


def verify(binary, bf16, nvfp4):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        a, b = bf16.name, nvfp4.name
        cache, compact, large = profiles(binary, bf16, root/"bf", 2)
        tiles, _, tiled = profiles(binary, nvfp4, root/"fp", 3)
        first, = run(binary, root/"bf/deploy.json", {a: (cache, large, 16)}, [a])
        second, = run(binary, root/"fp/deploy.json", {b: (tiles, tiled, 16)}, [b])
        deployment = root/"both.json"
        deployment.write_text(json.dumps(dict(models=[dict(path=name+"/package", prewarm=True)
                                                      for name in ("bf", "fp")])))
        selected = {a: (None, compact, 16), b: (tiles, tiled, 16)}
        outputs = run(binary, deployment, selected, [a, b, a, b])
        if outputs != [first, second, first, second]:
            raise ValueError("joint selection changed generated tokens")
        print("independent peak", large+tiled+32, "joint peak", compact+tiled+32, "MiB", selected)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("binary", "bf16", "nvfp4"):
        parser.add_argument(name, type=Path)
    verify(**vars(parser.parse_args()))
