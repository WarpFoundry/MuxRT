#!/usr/bin/env python3
"""Package a local Hugging Face decoder checkpoint as a single-session CUDA chat model.

The package holds the shipped Transformers chat worker as `model.py`, hard links to the
checkpoint's weights, tokenizer and config files under `checkpoint/`, and a `muxrt_model.json`
whose memory budget comes from the weight size unless `--resident-mib` overrides it.
"""

import argparse
import ast
import errno
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

from composition import unit_module

UNIT = "llm.transformers"
EXPORT = "worker"
CHECKPOINT_SUFFIXES = {".safetensors", ".json", ".txt", ".model", ".jinja", ".tiktoken"}
MIB = 1 << 20
# Loaded weights cost slightly more than the files hold (buffers, allocator rounding).
RESIDENT_MARGIN = 1.1
# The worker's CUDA context and the allocator headroom kept outside its fixed pool (192 MiB by
# default) are charged to the same device budget as the weights.
CUDA_RUNTIME_MIB = 512


def supported_architectures(worker):
    """The worker's literal `ARCHITECTURES` tuple, read without importing torch."""
    for node in ast.parse(worker.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ARCHITECTURES" for t in node.targets):
            return tuple(ast.literal_eval(node.value))
    raise ValueError(f"{worker} declares no ARCHITECTURES")


def check_checkpoint(checkpoint, supported):
    config = checkpoint / "config.json"
    if not config.is_file():
        raise ValueError(f"{checkpoint} has no config.json")
    architectures = json.loads(config.read_text()).get("architectures") or []
    if not architectures or set(architectures) - set(supported):
        raise ValueError(f"architecture {architectures or 'unknown'} is not supported; "
                         f"supported: {', '.join(supported)}")


def prepare(checkpoint, output, model, context, chunk, resident=None, worker=None):
    worker = worker or unit_module(UNIT, EXPORT)
    if context < 2 or chunk < 1 or (resident is not None and resident < 1):
        raise ValueError("expected context >= 2, a positive chunk and a positive resident budget")
    if output.exists():
        raise FileExistsError(output)
    check_checkpoint(checkpoint, supported_architectures(worker))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory) / "release"
        (stage / "checkpoint").mkdir(parents=True)
        shutil.copyfile(worker, stage / "model.py")
        files = ["model.py"]
        weights = 0
        for source in sorted(checkpoint.iterdir()):
            if source.suffix not in CHECKPOINT_SUFFIXES or not source.is_file():
                continue
            dest = stage / "checkpoint" / source.name
            try:
                os.link(source.resolve(), dest)
            except OSError as error:
                if error.errno not in (errno.EXDEV, errno.EPERM):
                    raise
                shutil.copy2(source, dest)
            files.append(f"checkpoint/{source.name}")
            if source.suffix == ".safetensors":
                weights += source.stat().st_size
        if not weights:
            raise ValueError("expected local safetensors weights")
        weights_mib = math.ceil(weights * RESIDENT_MARGIN / MIB)
        target = dict(context=context, chunk=chunk, max_sessions=1, requires=["cuda"],
                      resident_mib={"$device": resident or weights_mib + CUDA_RUNTIME_MIB,
                                    "cpu:0": resident or weights_mib},
                      work_mib={"$device": 256}, session_mib={"$device": 128})
        spec = dict(abi=1, model=model, entrypoint="model:build", tasks=["chat"], files=files,
                    targets={"cuda": target})
        (stage / "muxrt_model.json").write_text(json.dumps(spec, indent=2) + "\n")
        stage.rename(output)
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="local Hugging Face checkpoint directory")
    parser.add_argument("output", type=Path, help="package directory to create")
    parser.add_argument("--model", help="model name served to clients (default: checkpoint directory name)")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--resident-mib", type=int, help="override the resident budget estimated from file sizes")
    args = parser.parse_args()
    spec = prepare(args.checkpoint, args.output, args.model or args.checkpoint.resolve().name,
                   args.context, args.chunk, args.resident_mib)
    target = spec["targets"]["cuda"]
    print(f"{args.output}: {spec['model']}, context {target['context']}, "
          f"resident {target['resident_mib']['$device']} MiB")


if __name__ == "__main__":
    main()
