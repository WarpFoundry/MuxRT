"""Fingerprint Triton RMS reductions from a local vLLM 0.35 AOT replay."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


def reductions(data):
    # Read bounded JSON metadata only. Never load or execute cached code.
    kernels = {}
    for match in re.finditer(rb'\{"hash": "[0-9a-f]{64}", "target": ', data):
        snippet = data[match.start():match.start()+16384].decode("latin1")
        try:
            obj, _ = json.JSONDecoder().raw_decode(snippet)
        except ValueError:
            continue
        name = obj.get("name", "")
        if not name.startswith("triton_red_") or "rms_norm" not in name:
            continue
        spec = {k: obj[k] for k in ("hash", "num_warps", "warp_size", "target")}
        if kernels.setdefault(name, spec) != spec:
            raise ValueError(f"ambiguous reduction variant for {name}")
    if not kernels:
        raise ValueError("missing Triton RMS metadata")
    return kernels


def profile(log, cache, run):
    text = log.read_text()
    keys = re.findall(r"(?:saved AOT compiled function to|Directly load AOT compilation from path) "
                      r".*?/torch_aot_compile/([0-9a-f]{64})/rank_0_0/model\s", text)
    key, = keys
    artifact = cache/"torch_compile_cache"/"torch_aot_compile"/key/"rank_0_0/model"
    if str(artifact) not in text or not artifact.resolve().is_relative_to(cache.resolve()):
        raise ValueError("cache root differs from logged path")
    data = artifact.read_bytes()
    raw = run.read_bytes()
    result = json.loads(raw)
    if f"max_num_batched_tokens={result['cap']}." not in text:
        raise ValueError("scheduler cap differs from log")
    return dict(cache_key=key, artifact_sha256=sha256(data).hexdigest(),
                run_sha256=sha256(raw).hexdigest(), reductions=reductions(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("log", "cache", "run"):
        parser.add_argument(name, type=Path)
    print(json.dumps(profile(**vars(parser.parse_args())), sort_keys=True, indent=2))
