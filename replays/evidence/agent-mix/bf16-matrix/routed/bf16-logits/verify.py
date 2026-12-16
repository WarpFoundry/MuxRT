"""Run with replays/benchmarks/native_stock on PYTHONPATH and the checkpoint as argv[1]."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from check_client_burst import compare, read
from staggered_panel import sequence_groups


def check(root, model):
    profile = root / "descriptor.json"
    descriptor = profile.read_bytes()
    options = json.loads(descriptor)
    if options.get("paged_logits_dtype") != "BF16" or options.get("bf16_pack_experts") is not True:
        raise ValueError("expected BF16 vocabulary scores and lossless expert storage")
    prompts, workers, windows = set(), set(), []
    passed = True
    for seed in (20261217, 20261231):
        panel, _ = sequence_groups(model, profile, seed)
        current = {tuple(ids) for burst in panel for ids, _ in burst}
        if len(current) != 32 or prompts & current:
            raise ValueError("repeated prompt")
        prompts.update(current)
        folder = root / str(seed)
        for tag in ("bf16", "bf16-reverse"):
            run = read(folder, tag + "-muxrt")
            if run["plugin"] != sha256(descriptor).hexdigest():
                raise ValueError("different imported descriptor")
            workers.add(run["worker"])
            reference = read(folder, tag + "-vllm")
            if reference["runtime"].get("moe_backend") != "triton":
                raise ValueError("different reference backend")
        observed = []
        passed &= compare(folder, model, "bf16", seed, isolate_first=True, budget=6144,
                          check_order=True, engine_target=True, sequence_profile=profile,
                          observations=observed)
        if observed[0]["native_tokens"] != observed[1]["native_tokens"]:
            raise ValueError("native outputs changed across launch orders")
        windows.extend(window for row in observed for window in row["windows"])
    if len(workers) != 1:
        raise ValueError("worker changed between panels")
    windows.sort()
    if any(a[1] > b[0] for a, b in zip(windows, windows[1:])):
        raise ValueError("overlapping measurement windows")
    print("Verified", len(prompts), "distinct prompts with worker", workers.pop())
    return passed


if __name__ == "__main__":
    sys.exit(not check(Path(__file__).parent, Path(sys.argv[1])))
