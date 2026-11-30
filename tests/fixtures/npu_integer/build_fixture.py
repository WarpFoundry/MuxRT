"""Compile NPU tensor permutations and a quantized lookup table using offline tools."""

import argparse
from pathlib import Path
from pprint import pformat
import subprocess

import numpy as np
import openvino as ov
from openvino import opset13 as op


def build(root, compiler):
    root.mkdir(parents=True, exist_ok=True)
    graphs = {}
    profiles = []
    flags = {
        "fp32": "FP32",
        "int8": "I8",
        "uint8": "U8",
        "int16": "I16",
        "uint16": "U16",
        "int32": "I32",
        "uint32": "U32",
    }
    for name in [*flags, "lookup", "wide-int8", "wide-int32"]:
        wide = name.startswith("wide-")
        dtype = name.removeprefix("wide-")
        src, dst = ("int32", "int8") if name == "lookup" else (dtype, dtype)
        shape = [256, 1024] if wide else [1, 8]
        x = op.parameter(shape, np.dtype("float32" if src == "fp32" else src), name="x")
        x.output(0).get_tensor().set_names({"x"})
        if name == "lookup":
            codes = np.array([-128, 33, -7, 127, -61, 0, 82, -1], dtype=np.int8)
            y = op.gather(codes, x, np.int64(0), name="y")
        else:
            matrix = op.reshape(x, [1024, 256] if wide else [2, 4], False)
            y = op.reshape(op.transpose(matrix, [1, 0]), shape, False, name="y")
        y.output(0).get_tensor().set_names({"y"})
        xml = root / (name + ".xml")
        ov.save_model(ov.Model([y], [x]), xml, compress_to_fp16=False)
        settings = (
            f'--inputs_precisions="x:{flags[src]}" --inputs_layouts="x:NC" '
            f'--outputs_precisions="y:{flags[dst]}" --outputs_layouts="y:NC" --config NPU_PLATFORM="3720"'
        )
        blob = xml.with_suffix(".blob")
        subprocess.run(
            [compiler, xml, xml.with_suffix(".bin"), blob, settings], check=True
        )
        graph = dict(
            blob=blob.name,
            pci_ids=["0x8086:0xad1d"],
            min_graph_version="1.0",
            ports={
                "x": dict(direction="input", dtype=src, shape=shape),
                "y": dict(direction="output", dtype=dst, shape=shape),
            },
        )
        graphs[name] = graph
        profiles.append(
            dict(
                profile=name,
                tasks=["lookup" if name == "lookup" else "permute"],
                files=[blob.name],
                provider_options=graph,
            )
        )
    files = [row["blob"] for row in graphs.values()]
    small = {
        name: graph for name, graph in graphs.items() if not name.startswith("wide-")
    }
    profiles.append(
        dict(
            profile="package",
            tasks=["buffers"],
            files=[g["blob"] for g in small.values()],
            provider_options={"graphs": small},
        )
    )
    for profile in profiles:
        profile.update(
            resident_mib={"cpu:0": 128},
            session_mib={"cpu:0": 1},
            work_mib={"cpu:0": 16},
        )
    wide_plan = next(p for p in profiles if p["profile"] == "wide-int32")
    for mode, options in [
        ("direct", graphs["wide-int32"]),
        ("package", {"graphs": {"wide": graphs["wide-int32"]}}),
    ]:
        profiles.append(
            dict(
                wide_plan,
                profile="underfunded-" + mode,
                provider_options=options,
                resident_mib={"cpu:0": 1},
            )
        )
    next(p for p in profiles if p["profile"] == "wide-int8")["resident_mib"] = {
        "cpu:0": 1
    }
    spec = dict(
        abi=1,
        model="integer-ports",
        tasks=["lookup", "permute", "buffers"],
        files=files,
        targets={"intel-npu": profiles},
    )
    body = Path(__file__).with_name("model.py").read_text()
    (root / "muxrt_model.py").write_text("MUXRT_MODEL = " + pformat(spec) + "\n" + body)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("compiler", type=Path)
    args = p.parse_args()
    build(args.directory, args.compiler.resolve())
