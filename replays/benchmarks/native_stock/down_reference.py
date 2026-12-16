"""Offline reference for down_oracle samples from Qwen3-4B-NVFP4."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

H, K = 2560, 9728
RECORD = np.dtype([("activation", "<u2", K), ("output", "<u2", H),
                   ("codes", "u1", K//2), ("scales", "u1", K//16),
                   ("partials", "<f4", (7, H))])


def expand(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def rounded(x):
    bits = np.asarray(x, dtype="<f4").view("<u4")
    return ((bits + 32767 + ((bits >> 16) & 1)) >> 16).astype("<u2")


def unpack(codes, scales):
    if scales.max() >= 127:
        raise ValueError("invalid E4M3 scale")
    e = (scales >> 3).astype(int)
    scale = np.ldexp((scales & 7) + 8*(e != 0), np.maximum(e, 1)-10)
    values = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
    lut = np.concatenate([values, -values])
    out = np.empty((len(codes), codes.shape[1]*2), np.float32)
    out[:, ::2] = lut[codes & 15]
    out[:, 1::2] = lut[codes >> 4]
    out.reshape(*scales.shape, 16)[:] *= scale[..., None]
    return out.astype(np.float64)


def tensor(folder, layer, suffix, dtype):
    key = f"model.layers.{layer}.mlp.down_proj.{suffix}"
    index = folder/"model.safetensors.index.json"
    file = folder/(json.loads(index.read_text())["weight_map"][key] if index.exists()
                   else "model.safetensors")
    with file.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        entry = json.loads(f.read(size))[key]
    start, end = entry["data_offsets"]
    if np.prod(entry["shape"])*np.dtype(dtype).itemsize != end-start:
        raise ValueError(key)
    return np.memmap(file, dtype, "r", 8+size+start, tuple(entry["shape"]))


def compare(sample, folder, dense, layer):
    def get(name, dtype="u1"):
        return tensor(folder, layer, name, dtype)

    xg = get("input_global_scale", "<f4")[0]
    wg = get("weight_global_scale", "<f4")[0]
    alpha = (np.float32(1)/xg)*(np.float32(1)/wg)
    x = unpack(sample["codes"], sample["scales"])
    w = unpack(get("weight_packed"), get("weight_scale"))
    ref = (x @ w.T)*alpha
    target = rounded(ref)
    original = sample["output"]
    result = {}

    def error(key, value):
        result[key] = float(np.linalg.norm(value-ref)/np.linalg.norm(ref))

    for count in (1, 2, 4):
        partial = sample["partials"][:, count-1:2*count-1]
        sums = partial[:, 0].copy()
        for j in range(1, count):
            sums += partial[:, j]
        value = sums*alpha
        bits = rounded(value)
        error(f"fp32_{count}", value)
        error(f"bf16_{count}", expand(bits))
        result[f"changes_{count}"] = int(np.count_nonzero(bits != target))
        if count == 1 and not np.array_equal(original, bits):
            raise ValueError((layer, "stock BF16 mismatch", np.count_nonzero(original != bits)))
    error("rounding", expand(target))
    # Hold the runtime alpha constant when replacing just one operand.
    activation = expand(sample["activation"]).astype(np.float64)*xg
    error("activation", (activation @ w.T)*alpha)
    dense_w = expand(tensor(dense, layer, "weight", "<u2")).astype(np.float64)
    error("checkpoint", (x @ dense_w.T)*(float(wg)*alpha))
    if not np.isfinite(list(result.values())).all():
        raise ValueError(layer)
    return result


def report(folder, model, dense):
    rows = json.loads((folder/"rows.json").read_text())
    raw = (folder/"samples.bin").read_bytes()
    if len(rows) != 8:
        raise ValueError("expected eight terminal rows")
    samples = np.frombuffer(raw, RECORD).reshape(len(rows), 36)
    layers = [compare(samples[:, i], model, dense, i) for i in range(36)]
    return dict(rows=rows, sha256=hashlib.sha256(raw).hexdigest(), layers=layers,
                summary={k: (sum if k.startswith("changes") else np.median)([r[k] for r in layers])
                         for k in layers[0]})


if __name__ == "__main__":
    print(json.dumps(report(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
