"""Build a dual-target DDIM package. OpenVINO and the Intel compiler are offline tools."""

import argparse
import ast
from math import sqrt
from pathlib import Path
from pprint import pformat
from shutil import copyfile
import subprocess

import numpy as np
import openvino as ov
from openvino import opset13 as op

HERE = Path(__file__).resolve().parent
GPU = HERE.parents[2] / "src/products/muxrt/examples/latent_denoiser"


def build(directory, compiler):
    directory.mkdir(parents=True, exist_ok=True)
    source = (GPU / "muxrt_model.py").read_text()
    spec = next(
        ast.literal_eval(node.value)
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign) and node.targets[0].id == "MUXRT_MODEL"
    )
    copyfile(GPU / "muxrt_model.py", directory / "cuda_model.py")
    copyfile(GPU / "weights.bin", directory / "weights.bin")
    packed = (directory / "weights.bin").read_bytes()
    encoding, width = packed[:2]
    assert encoding == 3 and width == 2
    bits = int.from_bytes(packed[2:], "little")
    weights = np.array(
        [(((bits >> (3 * i)) & 7) - 4) / 8 for i in range(6 * width)], dtype=np.float32
    ).reshape(width, 6)
    graphs = {}
    alphas = [0.25, 0.49, 0.81, 1.0]
    flags = '--inputs_precisions="latent:FP32" --inputs_layouts="latent:NC" --outputs_precisions="updated:FP32" --outputs_layouts="updated:NC" --config NPU_PLATFORM="3720"'
    for idx, (a, b) in enumerate(zip(alphas, alphas[1:])):
        x = op.parameter([1, 2], np.float32, name="latent")
        x.output(0).get_tensor().set_names({"latent"})
        hidden = op.tanh(
            op.add(
                op.matmul(x, weights[:, :2].copy(), False, True),
                weights[:, 2] * (1 - a) + weights[:, 3],
            )
        )
        eps = op.matmul(hidden, weights[:, 4:].copy(), False, False)
        updated = op.add(
            op.multiply(x, np.float32(sqrt(b / a))),
            op.multiply(eps, np.float32(sqrt(1 - b) - sqrt(b / a) * sqrt(1 - a))),
            name="updated",
        )
        updated.output(0).get_tensor().set_names({"updated"})
        stage = directory / f"step-{idx}"
        ov.save_model(
            ov.Model([updated], [x]), stage.with_suffix(".xml"), compress_to_fp16=False
        )
        blob = stage.with_suffix(".blob")
        subprocess.run(
            [
                compiler,
                stage.with_suffix(".xml"),
                stage.with_suffix(".bin"),
                blob,
                flags,
            ],
            check=True,
        )
        graphs[str(idx)] = dict(
            blob=blob.name,
            min_graph_version="1.0",
            pci_ids=["0x8086:0xad1d"],
            ports={
                name: dict(direction=role, dtype="fp32", shape=[1, 2])
                for name, role in [("latent", "input"), ("updated", "output")]
            },
        )
    spec["targets"]["cuda"]["files"] = ["weights.bin", "cuda_model.py"]
    blobs = [g["blob"] for g in graphs.values()]
    spec["files"] += ["cuda_model.py", *blobs]
    spec["targets"]["intel-npu"] = dict(
        files=blobs,
        requires=["native-graph-v1"],
        resident_mib={"cpu:0": 128},
        session_mib={"cpu:0": 1},
        work_mib={"cpu:0": 16},
        provider_options={"graphs": graphs},
    )
    (directory / "muxrt_model.py").write_text(
        "MUXRT_MODEL = " + pformat(spec) + "\n" + (HERE / "sampler.py").read_text()
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("compiler", type=Path)
    args = cli.parse_args()
    build(args.directory, args.compiler.resolve())
