"""Build a qualification release, sharing unchanged model files on the checkpoint filesystem."""

import json
import os
import shutil


def write_release(source, destination, manifest, target, implementations):
    for declaration in (manifest, target):
        if "files" in declaration:
            declaration["files"].extend(sorted(implementations.keys() - set(declaration["files"])))
    destination.mkdir()
    for name in manifest["files"]:
        out = destination / name
        out.parent.mkdir(parents=True, exist_ok=True)
        if name in implementations:
            shutil.copyfile(implementations[name], out)
        else:
            os.link(source / name, out)
    (destination / "muxrt_model.json").write_text(json.dumps(manifest, indent=2) + "\n")
