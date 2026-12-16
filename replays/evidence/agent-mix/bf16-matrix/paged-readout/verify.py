"""Replay the native controls and both matched BF16 services on the measurement GPU."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

from check_client_burst import compare, read
from check_native_burst import check


def audit(plain, encoded):
    archive = Path(__file__).resolve().parent
    profiles = Path("extensions/dense-cuda")
    profile = profiles / "plain/plugin.json"
    seed, budget = 20261229, 5328
    pairs = set()
    for name, model, prompt in (("plain", plain, profile), ("encoded", encoded, profiles / "qk-moe/plugin.json")):
        root = archive / name
        print(name)
        check(root, model, prompt, budget, seed, 4)
        a, b = (read(root, tag) for tag in "ab")
        if b["paged_logits_dtype"] != "FP32":
            raise ValueError("unexpected native score precision")
        pairs.add((a["worker"], b["worker"]))
    if len(pairs) != 1:
        raise ValueError("worker pair changed")
    _, worker = pairs.pop()
    descriptor = (archive / "descriptor.json").read_bytes()
    if json.loads(descriptor) != dict(json.loads(profile.read_text()), max_sessions=4, paged_logits_dtype="BF16"):
        raise ValueError("unexpected installed options")
    passed = True
    reference = None
    for engine in ("vllm", "sglang"):
        root = archive / engine
        for tag in ("bf16", "bf16-reverse"):
            record = read(root, tag + "-muxrt")
            if record["worker"] != worker or record["plugin"] != sha256(descriptor).hexdigest():
                raise ValueError("worker or precision profile changed")
            if engine == "sglang" and read(root, tag + "-sglang")["runtime"].get("tied_head_equal") is not True:
                raise ValueError("missing tied vocabulary check")
        results = []
        passed &= compare(root, plain, "bf16", seed, sequence_profile=profile,
                          isolate_first=True, engine_target=True, budget=budget,
                          sglang=engine == "sglang", check_order=True, observations=results)
        for result in results:
            if reference is not None and result["native_tokens"] != reference:
                raise ValueError("native sequences differ across orders or services")
            reference = result["native_tokens"]
    return passed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("plain", type=Path)
    parser.add_argument("encoded", type=Path)
    sys.exit(not audit(**vars(parser.parse_args())))
