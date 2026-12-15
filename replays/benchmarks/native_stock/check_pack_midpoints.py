"""Verify the scale and lane coverage of the archived NVFP4 packing replay."""
from check_prefill_pack import DATA, read


def check(result):
    ref = read(DATA, "nvfp4-timing-final")
    if (result["vllm"] != "0.35.0" or result["torch"] != "2.14.0+cu130"
            or any(result[k] != ref[k] for k in ("gpu", "files"))):
        raise ValueError("different checkpoint, device or reference")
    scales = result["scales"]
    keys = {f"model.layers.{i}.{site}.{p}_proj.input_global_scale" for i in range(36)
            for site, parts in (("self_attn", ("q", "k", "v", "o")), ("mlp", ("gate", "up", "down")))
            for p in parts}
    values = set(scales.values())
    down = {v for k, v in scales.items() if ".down_proj." in k}
    if set(scales) != keys or len(values) != 125 or len(down) != 36 or min(values) <= 0:
        raise ValueError("incomplete scale coverage")
    plain = [(v, w, case) for v in sorted(values)
             for case in ("below+", "below-", "above+", "above-") for w in (4, 8)]
    gated = [(v, w, "silu") for v in sorted(down) for w in (4, 8)]
    for expected, trial in zip(plain+gated, result["trials"], strict=True):
        if trial != [*expected, 0, 0, []]:
            raise ValueError(f"expected {expected} without mismatches, found {trial}")
    count = len(plain)*0x7f80*16 + len(gated)*256*9728
    print(count, "E2M1 codes and", count//16, "E4M3 scales matched")


if __name__ == "__main__":
    check(read(DATA/"midpoints", "run"))
