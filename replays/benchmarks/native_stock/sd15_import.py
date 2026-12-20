"""Check both SD 1.5 VAE frontends against the bundled descriptor and corrupt ONNX edges."""
import argparse
import hashlib
import os
import subprocess
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnx

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from builders.graph.vae import build


def verify_execution(probe, checkpoint, template):
    noise = np.random.default_rng(193).standard_normal(16384).astype("<f2").tobytes()

    def run(descriptor):
        env = dict(os.environ, MUXRT_TEST_DESCRIPTOR=str(descriptor))
        env.pop("MUXRT_TEST_ALL_LATENTS", None)
        return subprocess.check_output([probe, checkpoint, "a lighthouse on a rocky coast"],
                                       input=noise, env=env, timeout=180)

    profile = json.loads(template.read_bytes())
    blocks = profile["vae"]["blocks"]
    blocks[5], blocks[6] = blocks[6], blocks[5]
    with tempfile.TemporaryDirectory() as tmp:
        changed = Path(tmp)/"changed.json"
        changed.write_text(json.dumps(profile))
        a, b = run(template), run(changed)
    # The probe returns two latent snapshots before the decoded RGB bytes.
    assert len(a) == len(b) == 65536 + 512*512*3
    assert a[:65536] == b[:65536] and a[65536:] != b[65536:]
    print("reordered RGB SHA256", hashlib.sha256(b[65536:]).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("exports", type=Path)
    parser.add_argument("--probe", type=Path)
    args = parser.parse_args()
    template = ROOT/"extensions/sd15-cuda/plugin.json"
    with tempfile.TemporaryDirectory() as tmp:
        empty = Path(tmp)/"template.json"
        profile = json.loads(template.read_bytes())
        del profile["vae"]
        empty.write_text(json.dumps(profile))
        for ext in ("pt2", "onnx"):
            result = build(args.exports/f"vae.{ext}", args.checkpoint, empty)
            assert result.encode() == template.read_bytes(), ext

    for case, reason in (("edge", "residual edge"), ("bias", "unpaired"), ("output", "spatial output")):
        model = onnx.load(args.exports/"vae.onnx", load_external_data=False)
        graph = model.graph
        if case == "edge":
            first, second, *_ = (n for n in graph.node if n.op_type == "Add")
            second.input[0] = first.input[0]
        elif case == "bias":
            conv = [n for n in graph.node if n.op_type == "Conv"]
            conv[2].input[2] = conv[3].input[2]
        else:
            graph.output[0].type.tensor_type.shape.dim[2].dim_value = 256
        # Preserve relative external weight locations.
        with tempfile.NamedTemporaryFile(dir=args.exports, suffix=".onnx") as stream:
            stream.write(model.SerializeToString())
            stream.flush()
            try:
                build(Path(stream.name), args.checkpoint, template)
            except ValueError as exc:
                assert reason in str(exc), exc
            else:
                raise AssertionError(f"accepted invalid {case}")

    if args.probe:
        verify_execution(args.probe, args.checkpoint, template)


if __name__ == "__main__":
    main()
