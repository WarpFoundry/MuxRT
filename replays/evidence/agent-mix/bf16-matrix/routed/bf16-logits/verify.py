"""Run with replays/benchmarks/native_stock on PYTHONPATH and the checkpoint as argv[1]."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

from check_client_burst import compare, read
from staggered_panel import sequence_groups


def check(root, model, engine=None):
    profile = root / "descriptor.json"
    descriptor = profile.read_bytes()
    options = json.loads(descriptor)
    if options.get("paged_logits_dtype") != "BF16" or options.get("bf16_pack_experts") is not True:
        raise ValueError("expected BF16 vocabulary scores and lossless expert storage")
    prompts, workers, windows = set(), set(), []
    passed = True
    verified = 0
    for seed in (20261217, 20261231):
        panel, _ = sequence_groups(model, profile, seed)
        current = {tuple(ids) for burst in panel for ids, _ in burst}
        if len(current) != 32 or prompts & current:
            raise ValueError("repeated prompt")
        prompts.update(current)
        folder = (root / "explicit" / engine if engine else root) / str(seed)
        ref = engine or "vllm"
        for tag in ("bf16", "bf16-reverse"):
            run = read(folder, tag + "-muxrt")
            if run["plugin"] != sha256(descriptor).hexdigest():
                raise ValueError("different imported descriptor")
            workers.add(run["worker"])
            reference = read(folder, tag + "-" + ref)
            if ref == "sglang":
                if reference["runtime"].get("tied_head_equal") is not True:
                    raise ValueError("missing tied head equality")
            elif reference["runtime"].get("moe_backend") != "triton":
                raise ValueError("different reference backend")
        observed = []
        try:
            passed &= compare(folder, model, "bf16", seed, isolate_first=True, budget=6144,
                              check_order=True, engine_target=True, sequence_profile=profile,
                              observations=observed, sglang=ref == "sglang")
        except ValueError as exc:
            print(seed, "rejected", exc)
            passed = False
            continue
        verified += len(current)
        if observed[0]["native_tokens"] != observed[1]["native_tokens"]:
            raise ValueError("native outputs changed across launch orders")
        windows.extend(window for row in observed for window in row["windows"])
    if len(workers) != 1:
        raise ValueError("worker changed between panels")
    windows.sort()
    if any(a[1] > b[0] for a, b in zip(windows, windows[1:])):
        raise ValueError("overlapping measurement windows")
    print("Valid comparisons for", verified, "of", len(prompts), "prompts with worker", workers.pop())
    return passed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--explicit", choices=["vllm", "sglang"],
                        help="audit the checkpoint with an explicitly serialized tied head")
    args = parser.parse_args()
    sys.exit(not check(Path(__file__).parent, args.model, args.explicit))
