"""Compare serial 4096-token plans with matched 4B controls."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

from check_blind import FOLDER
from check_serial import measure, paired_interval, rates, read
from check_staggered import mixed_times
from staggered_panel import extended_panel, extended_rows, identity, schedule_digest

ROOT = FOLDER.parent.parent/"extended"
DIGEST = "50c10b33c68e9e4e582d7acdd62c582c7365cbe9f3c951330f6de4e6c95825e0"
WORKER = "90f2cdf6f30a9699dc5bb1c67de451bd2ac5d2a8da31b93dd61480d41764c2bf"
PLUGIN = "0fac1a3e9970ba3cbbfa38ddc423d391ef6ab21b7f275f0abc0b32c48510414f"


def span_events(row, prompt, count):
    return mixed_times(row, prompt, 1024, False, fill=True)


def audit(mode, model):
    panel = extended_panel(model)
    tasks = extended_rows(model)
    if schedule_digest(panel) != DIGEST or len({tuple(t["tokens"]) for t in tasks}) != 8:
        raise ValueError("changed lookup panel")
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    checkpoint = identity(model)
    results = []
    for engine in ("vllm", "native"):
        native = engine == "native"
        name = mode+"-"+engine
        run = read(ROOT, name)
        base = read(FOLDER, name)
        if native:
            base.update(worker=WORKER, plugin=PLUGIN, mixed=False,
                        resident={"bf16": 12025, "nvfp4": 6454}[mode])
        else:
            base["runtime"].update(kv_bytes=2*4096*36*2*1024*2, blocks=512, max_len=4096)
        base["schedule"] = schedule_digest(panel)
        if (any(run[k] != v for k, v in checkpoint.items()) or
                any(run[k] != v for k, v in base.items() if k != "trials")):
            raise ValueError("changed deployment or schedule")
        rows = measure(panel, run, native, event_times=span_events)
        correct = set()
        for i, (row, task) in enumerate(zip(rows, tasks+tasks[::-1], strict=True)):
            text = tokenizer.decode(row[4], skip_special_tokens=False)
            if text.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip() == task["answer"]:
                correct.add(i)
        changes = [x[0] for x, y in zip(rows[:8], rows[::-1][:8]) if x[4] != y[4]]
        print(name, rates(rows), "correct", len(correct), "order-dependent streams", changes)
        if changes:
            raise ValueError("serial replay changed output across orders")
        results.append((rows, correct))
    (stock, required), (candidate, passed) = results
    print("lost", sorted(required-passed), "gained", sorted(passed-required))
    print("paired intervals", [paired_interval(candidate, stock, i) for i in (1, 2, 3)])
    for i in range(8):
        print(stock[i][0], *(rates([r[i], r[-1-i]])[:2] for r in (stock, candidate)))
    return required <= passed and all(sum(r[i] for r in candidate) < sum(r[i] for r in stock)
                                      for i in (1, 2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("bf16", "nvfp4"):
        parser.add_argument(key, type=Path)
    results = [audit(mode, model) for mode, model in vars(parser.parse_args()).items()]
    if not all(results):
        raise SystemExit("Extended context speed or answer retention remains open")
