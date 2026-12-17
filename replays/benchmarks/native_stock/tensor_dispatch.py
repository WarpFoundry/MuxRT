"""Replay registered projection variants on real single-file BF16 weights. No Torch."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]


def extract(path, name, embeddings, output):
    with path.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        if not 0 < size <= 100_000_000:
            raise ValueError("invalid safetensors header")
        tensors = json.loads(f.read(size))
        projection = tensors[name]
        rows, width = projection["shape"]
        if not 0 < rows <= 65536 or rows % 2 or not 0 < width <= 8192 or width % 16:
            raise ValueError("expected even row count and width divisible by 16")
        digest = hashlib.sha256()
        with output.open("wb") as dest:
            for tensor, count in [(projection, rows), (tensors[embeddings], 32)]:
                n, k = tensor["shape"]
                lo, hi = tensor["data_offsets"]
                if (tensor["dtype"] != "BF16" or k != width or n < count or
                        lo < 0 or hi - lo != n * k * 2):
                    raise ValueError("incompatible projection or embedding")
                f.seek(8 + size + lo)
                data = f.read(count * k * 2)
                if len(data) != count * k * 2:
                    raise ValueError("truncated tensor")
                digest.update(data)
                dest.write(data)
    return rows, width, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--matrix", default="model.layers.0.mlp.gate_proj.weight")
    parser.add_argument("--embeddings", default="model.embed_tokens.weight")
    parser.add_argument("--compare", action="store_true", help="compare dynamic, planned and graph steps")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        binary = Path(directory) / "dispatch"
        data = Path(directory) / "rows"
        rows, width, digest = extract(args.weights, args.matrix, args.embeddings, data)
        subprocess.run(["nvcc", "--default-stream", "per-thread", "-O3", "-std=c++17", "-arch=native", f"-DMUXRT_WIDTH={width}",
                        "-I", ROOT / "src/platform/native/include",
                        "-I", ROOT / "src/plugins/devices/cuda/native/include",
                        Path(__file__).with_suffix(".cu"), "-o", binary], check=True)
        command = [binary, data, str(rows), digest]
        if args.compare:
            command.append("--compare")
        result = json.loads(subprocess.check_output(command))
        print(json.dumps(dict(matrix=args.matrix, embeddings=args.embeddings,
                              input_sha256=digest, **result)))


if __name__ == "__main__":
    main()
