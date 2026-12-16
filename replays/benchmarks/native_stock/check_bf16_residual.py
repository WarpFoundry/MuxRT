"""Audit the small BF16 residual change against the previous worker and vLLM."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

from check_client_burst import measure_stream, read, verify
from check_staggered import score
from staggered_panel import four_panel, identity, quality_rows, schedule_digest

SEEDS = (408024, 20261216, 190731, 812249)
HOLD = 7831037


def audit(root, model):
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    checkpoint = identity(model)
    configs = {}
    seen = set()
    passed = True
    for seed in (*SEEDS, HOLD):
        panel = four_panel(model, seed)
        inputs = {tuple(ids) for group in panel for ids, _ in group}
        if len(inputs) != 64 or seen & inputs:
            raise ValueError("repeated evaluation input")
        seen.update(inputs)
        expected = dict(checkpoint, seed=seed, schedule=schedule_digest(panel))
        tasks = quality_rows(model, quality_seed=seed)

        def evaluate(arm, folder, name):
            run = read(folder, name)
            engine = "vllm" if arm == "stock" else "muxrt"
            verify(run, expected, engine, "bf16", 448*2**20)
            rates, _, output, _ = measure_stream(panel, run.pop("trials"))
            config = {k: v for k, v in run.items() if k not in expected}
            if configs.setdefault(arm, config) != config:
                raise ValueError("changed runtime")
            grades, _ = score(tokenizer, *tasks, zip(output[::2], output[1::2], strict=True))
            correct = {tasks[j][i]["id"] for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}
            return rates, output, correct

        old = evaluate("native", root, f"native-{seed}")
        for suffix in (("", "-reverse") if seed == HOLD else ("",)):
            if seed == HOLD:
                stock = evaluate("stock", root/"hold", "bf16"+suffix+"-vllm")
                new = evaluate("exact", root/"hold", "bf16"+suffix+"-muxrt")
            else:
                stock, new = [evaluate(arm, root, f"{arm}-{seed}") for arm in ("stock", "exact")]
            print(seed, "previous", len(old[2]), "lost", sorted(old[2]-new[2]), "gained", sorted(new[2]-old[2]))
            gain = [100*(a/b-1) for a, b in zip(new[0][:2], stock[0][:2], strict=True)]
            equal = sum(a[0] == b[0] for a, b in zip(new[1], stock[1], strict=True))
            print(str(seed)+suffix, "current/reference", len(new[2]), len(stock[2]), "first IDs equal", equal,
                  "lost", sorted(stock[2]-new[2]), "gains", *(f"{g:+.2f}%" for g in gain))
            passed &= new[2] >= stock[2] and min(gain) > 0
    if configs["exact"]["worker"] == configs["native"]["worker"]:
        raise ValueError("missing previous worker")
    return passed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if audit(args.root, args.model) else 1)
