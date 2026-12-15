"""Replay full BF16 and unchanged NVFP4 against matched single-GPU controls."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

from check_bf16_policy import FOLDER, WORKER, audit, quality_rows, read, schedule, score, validate
from check_decode_width import STABLE, CURRENT, quality

DATA = FOLDER/"deployed"
BINARY = "cf89ef09e91bcb923d1f26f722acf31a0abab674140345bb28b2ab68b5f2f864"
PLUGINS = {
    "bf16": "ac0cc3126e9e28a2ee3c2931e76f9791dfbb3999ec7bde4b179374bf012da672",
    "nvfp4": "7011cc9c0009255f9f64d3c46227548ce235117e0ea934d2b49e0c6eb00e82d3",
}


def verify(mode, model):
    full = mode == "bf16"

    def receipt(name, folder=DATA):
        run = read(folder, name)
        if (run["worker"] != BINARY or run["plugin"] != PLUGINS[mode]
                or run["bf16_reduction"] != ("full" if full else None)):
            raise ValueError("unexpected worker or reduction policy")
        return run

    if full:
        budget = receipt("full")
        trial = read(FOLDER, "full")
        if (trial["worker"] != WORKER or any(trial[k] != budget[k] for k in ("files", "gpu"))
                or validate(model, budget) != (validate(model, trial)[0], [])):
            raise ValueError("different responses across budgets or workers")

    panel = schedule(model, False)
    receipt(mode+"-timing-final")
    control = dict(controls=FOLDER, full_reduction=True) if full else {}
    ref, tokens = audit(mode, "vllm-0", panel, **control)
    rates, actual = audit(mode, "timing-final", panel, candidate=DATA, worker=BINARY, bf16_cap=256)
    print(mode, "vLLM", ref, "MuxRT", rates)
    if actual != tokens:
        raise ValueError("timing tokens differ")
    for field in ("incoming_tokens_per_s", "ongoing_tokens_per_s"):
        if rates[field] <= ref[field]:
            raise ValueError("missing throughput improvement in "+field)

    failures = set()
    for holdout in (False, True):
        items = schedule(model, True, holdout=holdout)

        def outputs(path, worker):
            folder = path/"holdout" if holdout else path
            if path == DATA:
                receipt(mode+"-quality-final", folder)
            return audit(mode, "quality-final", items, candidate=folder, worker=worker, bf16_cap=256)[1]

        new = outputs(DATA, BINARY)
        if full:
            if not holdout and new != outputs(FOLDER, WORKER):
                raise ValueError("BF16 quality streams differ from full reduction trial")
            tok = Tokenizer.from_file(str(model/"tokenizer.json"))
            tasks = quality_rows(model, holdout=holdout)
            source = DATA/"holdout" if holdout else FOLDER
            _, stock = audit(mode, "quality-vllm-0", items, controls=source, full_reduction=True)
            grades = score(tok, *tasks, new)[0]
            expected = score(tok, *tasks, stock)[0]
            print("holdout" if holdout else "original", "MuxRT", list(map(sum, grades)),
                  "vLLM", list(map(sum, expected)))
            for column, actual, ref in zip(tasks, grades, expected, strict=True):
                for task, ok, was_ok in zip(column, actual, ref, strict=True):
                    if was_ok and not ok:
                        failures.add(task["id"])
        else:
            if new != outputs(STABLE, CURRENT):
                raise ValueError("NVFP4 quality tokens changed")
            failures.update(quality(mode, model, STABLE, CURRENT, holdout))
    if failures:
        raise SystemExit(f"missed answers solved by vLLM controls {sorted(failures)}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=tuple(PLUGINS))
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    verify(args.mode, args.model)
