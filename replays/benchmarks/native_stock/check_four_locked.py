"""Compare full generations under identical four-wide prefill and decode assignments."""
from collections import Counter
from pathlib import Path
import sys

from tokenizers import Tokenizer

from check_four import ROOT, SEED, measure, read
from check_four_split import FOLDER, PANELS
from check_staggered import score
from staggered_panel import four_panel, identity, quality_rows, schedule_digest


def verify_tactics(control, down, swaps):
    def table(rows):
        entries = {(m, k, n): tactic for m, k, n, tactic in rows}
        if not entries or len(entries) != len(rows):
            raise ValueError("empty or duplicate tactic table")
        return entries

    target = table(control)
    for m, k, n, restricted, tuned in swaps:
        if (k, n) != (4864, 2560) or target[m, k, n] != tuned or restricted == tuned:
            raise ValueError("unexpected down projection swap")
        target[m, k, n] = restricted
    if not swaps or table(down) != target:
        raise ValueError("uncontrolled tactic change")


def outputs(panel, record):
    if schedule_digest(panel) != record["schedule"]:
        raise ValueError("changed panel")
    rows = []
    for group, item in zip(panel, record["trials"], strict=True):
        if item["steps"] != [[len(ids) for ids, _ in group]] + [[1]*4]*63:
            raise ValueError("changed dispatch")
        for (_, length), tokens in zip(group, item["tokens"], strict=True):
            if len(tokens) != length:
                raise ValueError("short generation")
            rows.append(tokens)
    return rows


def dispatch_shape(group, steps):
    lengths = [len(ids) for ids, _ in group]
    remaining = []
    batches = []
    for step in steps:
        arrivals = [n for n in step if n != 1]
        if len(step) > 4 or not step or step.count(1) != len(remaining):
            raise ValueError("missing or extra decode work")
        if arrivals:
            batches.append(tuple(step))
        remaining = [n-1 for n in remaining if n > 1] + [63]*len(arrivals)
    if remaining or [n for step in batches for n in step if n > 1] != lengths:
        raise ValueError("missing or reordered prompt")
    return tuple(batches)


def audit(model):
    stock = read(ROOT/"readout", "nvfp4-vllm")
    config = dict(identity(model), runtime=stock["runtime"], version=stock["version"],
                  cap=stock["cap"], autotune=True)
    runs = {name: read(FOLDER/"locked", name) for name in ("control", "down")}
    for run in runs.values():
        if any(run[k] != v for k, v in config.items()) or set(run["panels"]) != set(map(str, PANELS)):
            raise ValueError("changed stock engine or panel set")
    verify_tactics(runs["control"]["tactics"], runs["down"]["tactics"],
                   read(ROOT/"stream/sites", "down")["swaps"])
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    totals = Counter()
    if runs["control"]["panels"] != runs["down"]["panels"]:
        raise ValueError("fixed dispatch generations differ")
    geometries = {}
    for seed in PANELS:
        panel = four_panel(model, seed)
        tasks = quality_rows(model, quality_seed=seed)
        streams = {name: outputs(panel, run["panels"][str(seed)]) for name, run in runs.items()}
        base = read(ROOT/"readout", "new-a") if seed == SEED else read(FOLDER, f"{seed}-release")
        for name, run in (("native", base), ("async", read(FOLDER, f"{seed}-stock"))):
            if any(run[k] != config[k] for k in ("files", "gpu")) or run["schedule"] != schedule_digest(panel):
                raise ValueError("different inputs")
            streams[name] = measure(panel, run["trials"], name == "native")[1]
        trace = read(FOLDER/"locked", f"{seed}-traced")
        if any(trace[k] != v for k, v in dict(stock, schedule=schedule_digest(panel)).items() if k != "trials"):
            raise ValueError("changed traced deployment")
        streams["trace"] = measure(panel, trace["trials"], False)[1]
        passed, answers = {}, {}
        for name, rows in streams.items():
            grades, text = score(tokenizer, *tasks, zip(rows[::2], rows[1::2], strict=True))
            passed[name] = {tasks[j][i]["id"] for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}
            answers[name] = [x for pair in zip(*text, strict=True) for x in pair]
            totals[name] += len(passed[name])
        labels = [task["id"] for pair in zip(*tasks, strict=True) for task in pair]
        for i, (group, steps) in enumerate(zip(panel, trace["steps"], strict=True)):
            shape = dispatch_shape(group, steps)
            counts = geometries.setdefault(shape, Counter())
            counts["groups"] += 1
            for j in range(4*i, 4*i+4):
                left, right = streams["control"][j], streams["trace"][j]
                counts["first"] += left[0] != right[0]
                counts["answer"] += answers["control"][j] != answers["trace"][j]
                if labels[j] in passed["control"] ^ passed["trace"]:
                    print("changed", seed, labels[j], shape, "trace correct", labels[j] in passed["trace"])
        print(seed, {k: len(v) for k, v in passed.items()})
        for left, right in (("native", "control"), ("native", "down"), ("control", "down"),
                            ("async", "control"), ("trace", "control")):
            diff = Counter(first=sum(a[0] != b[0] for a, b in zip(streams[left], streams[right], strict=True)),
                           answer=sum(a != b for a, b in zip(answers[left], answers[right], strict=True)),
                           lost=len(passed[left]-passed[right]), gained=len(passed[right]-passed[left]))
            totals.update({f"{left}/{right} {k}": v for k, v in diff.items()})
            print(left, right, dict(diff), sorted(passed[left] ^ passed[right]))
    for shape, counts in sorted(geometries.items()):
        print(shape, dict(counts))
    print(dict(sorted(totals.items())))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
