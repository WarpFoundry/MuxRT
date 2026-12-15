"""Fingerprint local Triton reduction arithmetic without loading cached code."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from check_nvfp4_reductions import CACHE


def specs():
    kernels = {}
    for cap in (128, 320, 0):
        record = json.loads((CACHE/f"fresh-{cap}.json").read_text())
        for name, meta in record["reductions"].items():
            if name.startswith("triton_red_fused_fused_add_rms_norm_scaled_fp4_quant_"):
                kernels[meta["hash"]] = (name, meta["num_warps"])
    return kernels


def profile(folder):
    expected = specs()
    result = {}
    for path in folder.glob("*/triton_red_fused_fused_add_rms_norm_scaled_fp4_quant_*.json"):
        meta = json.loads(path.read_text())
        key = meta["hash"]
        if key not in expected:
            continue
        if (path.stem, meta["num_warps"]) != expected[key]:
            raise ValueError("kernel metadata differs from frozen control")
        ptx = path.with_suffix(".ptx").read_bytes()
        prefix, sep, _ = ptx.partition(b"shfl.sync")
        if not sep:
            raise ValueError("missing warp reduction")
        ops = [line.split()[0] for line in prefix.decode().splitlines()
               if line.strip().startswith(("mul.f32x2", "fma.rn.f32x2"))]
        record = dict(name=path.stem, warps=meta["num_warps"], ptx_sha256=sha256(ptx).hexdigest(),
                      arithmetic=ops)
        if result.setdefault(key, record) != record:
            raise ValueError("ambiguous PTX")
    if result.keys() != expected.keys():
        raise ValueError("missing compiled RMSNorm kernel")
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(profile(parser.parse_args().folder), sort_keys=True, indent=2))
