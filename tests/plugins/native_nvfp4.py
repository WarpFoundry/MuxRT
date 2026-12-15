"""Inspect a compressed-tensors Qwen3-4B fixture without loading its GPU weights."""
from argparse import ArgumentParser
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory


def verify(worker, model):
    config = json.loads((model / "config.json").read_text())
    source = model / "model.safetensors"
    with source.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
        end = max(v["data_offsets"][1] for k, v in header.items() if k.endswith("_global_scale"))
        scalars = f.read(end)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "config.json").write_text(json.dumps(config))
        # Sparse body. Inspection reads only the header and FP32 global scales.
        with (root / source.name).open("wb") as f:
            f.write(struct.pack("<Q", size))
            f.write(json.dumps(header, separators=(",", ":")).encode().ljust(size))
            f.write(scalars)
            f.truncate(source.stat().st_size)

        def inspect(error=None):
            result = subprocess.run([worker, "--inspect", root, worker.with_name("plugin.json")],
                                    capture_output=True, text=True)
            if error:
                if not result.returncode or error not in result.stderr:
                    raise AssertionError((error, result.stdout, result.stderr))
            else:
                result.check_returncode()
                target = json.loads(result.stdout)["target"]
                assert target["chunk"] == target["context"] == 1024
                assert target["max_sessions"] == 2

        inspect()
        group = next(iter(config["quantization_config"]["config_groups"].values()))
        group["input_activations"]["group_size"] = 32
        (root / "config.json").write_text(json.dumps(config))
        inspect("unsupported dense quantization")
        group["input_activations"]["group_size"] = 16
        (root / "config.json").write_text(json.dumps(config))
        name = "model.layers.0.self_attn.k_proj.input_global_scale"
        start = header[name]["data_offsets"][0]
        for value, error in [(float("nan"), "invalid NVFP4 global scale"),
                             (0., "invalid NVFP4 global scale"),
                             (2 * struct.unpack_from("<f", scalars, start)[0], "inconsistent NVFP4 fused scales")]:
            with (root / source.name).open("r+b") as f:
                f.seek(8 + size + start)
                f.write(struct.pack("<f", value))
            inspect(error)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    verify(args.worker, args.model)
