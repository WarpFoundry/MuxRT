"""Download and verify the exact base revision named by a local Kev adapter and decision head."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile


def install(adapter, root):
    import torch
    from huggingface_hub import HfApi, snapshot_download

    repo = json.loads((adapter / "adapter_config.json").read_text())[
        "base_model_name_or_path"
    ]
    revision = torch.load(adapter / "head.pt", map_location="cpu", weights_only=True)[
        "base_revision"
    ]
    api = HfApi()
    meta = api.model_info(repo, revision=revision, files_metadata=True)
    if meta.sha != revision:
        raise ValueError("head requires an immutable commit ID")
    folder = root / repo.split("/")[-1]
    files = [
        f
        for f in meta.siblings
        if f.rfilename.endswith(".safetensors")
        or f.rfilename in ("config.json", "model.safetensors.index.json")
    ]
    if not any(f.rfilename.endswith(".safetensors") for f in files):
        raise ValueError("no model weights in revision")
    if (folder / "source-revision").is_file() and (
        folder / "source-revision"
    ).read_text().strip() != revision:
        raise ValueError("another base revision is installed in that folder")
    snapshot_download(
        repo,
        revision=revision,
        local_dir=folder,
        allow_patterns=[f.rfilename for f in files],
    )
    for f in files:
        if f.rfilename.endswith(".safetensors"):
            with (folder / f.rfilename).open("rb") as src:
                digest = hashlib.file_digest(src, "sha256").hexdigest()
            if not f.lfs or digest != f.lfs.sha256:
                raise ValueError("weight hash mismatch for " + f.rfilename)
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as out:
        out.write(revision + "\n")
    Path(out.name).replace(folder / "source-revision")
    return folder


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("adapter", type=Path)
    p.add_argument("bases", type=Path)
    a = p.parse_args()
    print(install(a.adapter, a.bases))
