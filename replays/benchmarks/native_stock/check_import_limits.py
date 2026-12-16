"""Verify the packaged four-session replay against prior native and stock runs."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from tokenizers import Tokenizer

from check_four import DIGEST, ROOT, SEED, measure, read
from check_staggered import score
from staggered_panel import four_panel, quality_rows, schedule_digest

WORKER = "d29289619e1c7ef93739497b02ff6af1e31b68f2ea2b10677fc78d8f83f43a26"
DENSE = Path(__file__).resolve().parents[3]/"extensions/dense-cuda"


def check(mode, model):
    if mode == "bf16":
        prior = read(ROOT/"readout", "bf16-new")
        stock = read(ROOT, "bf16-vllm")
    else:
        prior = read(ROOT/"stripes", "Qwen3-4B-NVFP4-new-a")
        stock = read(ROOT/"stripes", "stock")
    run = read(ROOT/"limits", mode+"-native")
    profile = json.loads((DENSE/"qk-norm/plugin.json").read_text())
    profile["max_sessions"] = 4
    plugin = sha256(json.dumps(profile, sort_keys=True, indent=2).encode()).hexdigest()
    expected = dict(prior, worker=WORKER, plugin=plugin, version="MuxRT limits-preview")
    if any(run[k] != v for k, v in expected.items() if k != "trials"):
        raise ValueError("changed native deployment")
    panel = four_panel(model, SEED)
    if (schedule_digest(panel) != DIGEST or run["schedule"] != DIGEST
            or any(run[k] != stock[k] for k in ("schedule", "files", "gpu"))):
        raise ValueError("changed inputs, checkpoint or device")
    tokenizer_path = model/"tokenizer.json"
    if sha256(tokenizer_path.read_bytes()).hexdigest() != run["tokenizer"]:
        raise ValueError("unexpected tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tasks = quality_rows(model, quality_seed=SEED)

    def successes(output):
        grades, _ = score(tokenizer, *tasks, zip(output[::2], output[1::2], strict=True))
        return {tasks[j][i]["id"] for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}

    base, reference, _ = measure(panel, stock["trials"], False)
    _, previous, _ = measure(panel, prior["trials"], True)
    rates, actual, wide = measure(panel, run["trials"], True)
    if actual != previous or wide != 1008:
        raise ValueError("changed native tokens or batch widths")
    correct, required = successes(actual), successes(reference)
    print(mode, "tokens/s", [round(v, 2) for v in rates], "correct", len(correct),
          "archived vLLM", [round(v, 2) for v in base], len(required),
          "lost", sorted(required-correct))
    if not required <= correct or any(v <= b for v, b in zip(rates[:2], base[:2])):
        raise ValueError("four-way comparison failed")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("bf16", "nvfp4"):
        parser.add_argument(name, type=Path)
    for precision, checkpoint in vars(parser.parse_args()).items():
        check(precision, checkpoint)
