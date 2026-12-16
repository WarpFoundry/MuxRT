"""Compare both fresh orders and retain every earlier four-way reference success."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

from check_client_burst import read
from check_four import DIGEST, ROOT, SEED, measure
from check_staggered import score
from staggered_panel import four_panel, identity, quality_rows, schedule_digest

WORKER = "e3afe4e71a90718fbe887d8e426f72283b32843e65e910f06d0eda6208fabb66"


def scoring(model):
    tasks = quality_rows(model, quality_seed=SEED)
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    names = [item["id"] for pair in zip(*tasks, strict=True) for item in pair]

    def successes(output):
        grades, _ = score(tokenizer, *tasks, zip(output[::2], output[1::2], strict=True))
        return {tasks[j][i]["id"] for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}

    return names, successes


def check(root, model, mode):
    panel = four_panel(model, SEED)
    if schedule_digest(panel) != DIGEST:
        raise ValueError("unexpected prompt IDs or grouping")
    names, successes = scoring(model)
    expected = dict(identity(model), schedule=DIGEST)
    stock, native = mode+"-vllm", mode+"-native"
    control = read(ROOT, stock)
    earlier = read(ROOT/"limits", native)
    for run in control, earlier:
        if any(run[k] != v for k, v in expected.items()):
            raise ValueError("checkpoint, schedule or GPU mismatch")
    _, previous, _ = measure(panel, earlier.pop("trials"), True)
    earlier.update(worker=WORKER, version="MuxRT 0.1.0")
    if mode == "bf16":
        earlier.update(layout="projection-cache-36", resident=14128)
    control.pop("trials")

    def reference(folder):
        report = read(folder, stock)
        trials = report.pop("trials")
        if report != control:
            raise ValueError("changed reference settings")
        rates, output, _ = measure(panel, trials, False)
        return rates, output, successes(output)

    historical = reference(ROOT)[2] | reference(ROOT/"reverse")[2]
    fresh = {folder: reference(folder) for folder in (root, root/"reverse")}
    required_all = historical | successes(previous)
    for _, _, required in fresh.values():
        required_all.update(required)
    passed = True
    for folder, (baseline, expected_out, required) in fresh.items():
        current = read(folder, native)
        trials = current.pop("trials")
        if current != earlier:
            raise ValueError("changed native settings")
        rates, output, wide = measure(panel, trials, True)
        correct = successes(output)
        first = {task for task, a, b in zip(names, output, expected_out, strict=True) if a[0] != b[0]}
        gain = [round(100*(a/b-1), 2) for a, b in zip(rates, baseline, strict=True)]
        print(mode, folder.name, "vLLM", [round(v, 2) for v in baseline], len(required),
              "native", [round(v, 2) for v in rates], len(correct), "wide steps", wide,
              "gain %", gain, "lost", sorted(required-correct), "gained", sorted(correct-required),
              "lost at first token", sorted((required-correct) & first),
              "previous vLLM losses", sorted(historical-correct),
              "changed native streams", sum(a != b for a, b in zip(output, previous, strict=True)))
        passed &= required_all <= correct
        passed &= all(a > b for a, b in zip(rates[:2], baseline[:2], strict=True))
    return passed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("mode", choices=("bf16", "nvfp4"))
    raise SystemExit(0 if check(**vars(parser.parse_args())) else 1)
