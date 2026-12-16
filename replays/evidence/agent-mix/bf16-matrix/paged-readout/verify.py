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
    outputs, plugins, workers = {}, {}, {}

    def crossover(name, kind, before, after, trial=seed):
        model, prompt = (plain, profile) if kind == "dense" else (encoded, profiles / "qk-moe/plugin.json")
        root = archive / name
        print(name)
        ids = check(root, model, prompt, budget, trial, 4)
        if outputs.setdefault((kind, trial), ids) != ids:
            raise ValueError("native row outputs changed between experiments")
        for tag, build in (("a", before), ("b", after)):
            row = read(root, tag)
            if workers.setdefault(build, row["worker"]) != row["worker"]:
                raise ValueError("worker changed between experiments")
            if (row["paged_logits_dtype"] != "FP32" or
                    plugins.setdefault(kind, row["plugin"]) != row["plugin"]):
                raise ValueError("precision or installed profile changed")

    crossover("plain", "dense", "original", "batch")
    crossover("encoded", "moe", "original", "batch")
    for trial in (seed, 20261231):
        crossover(f"quad/{trial}", "dense", "batch", "quad", trial)
    for build in ("unrestricted", "limited"):
        for kind in ("dense", "moe"):
            crossover(f"append/{build}-{kind}", kind, "quad", build)
    if len(set(workers.values())) != len(workers):
        raise ValueError("expected distinct builds")

    descriptor = (archive / "descriptor.json").read_bytes()
    if json.loads(descriptor) != dict(json.loads(profile.read_text()), max_sessions=4, paged_logits_dtype="BF16"):
        raise ValueError("unexpected installed options")
    passed = True
    reference = None
    for folder, build in ((archive, workers["batch"]), (archive / "quad", workers["quad"]),
                          (archive / "append", workers["limited"])):
        print("External comparisons for", build)
        for engine in ("vllm", "sglang"):
            root = folder / engine
            for tag in ("bf16", "bf16-reverse"):
                record = read(root, tag + "-muxrt")
                if record["worker"] != build or record["plugin"] != sha256(descriptor).hexdigest():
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
