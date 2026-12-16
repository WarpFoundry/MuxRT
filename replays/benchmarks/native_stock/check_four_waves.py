"""Cross first-wave width and down-projection choice without changing input tokens."""
from collections import Counter
from pathlib import Path
import sys

from tokenizers import Tokenizer

from check_four import ROOT, SEED, measure, read
from check_four_locked import dispatch_shape, verify_tactics
from check_four_split import FOLDER, PANELS
from check_staggered import score
from check_four_stripes import DATA, WORKER
from four_locked import WIDTHS, dispatches
from staggered_panel import four_panel, identity, quality_rows, schedule_digest

LOCKED = FOLDER/"locked"


def unpack(panel, record):
    if record["schedule"] != schedule_digest(panel):
        raise ValueError("changed request schedule")
    results = {n: [] for n in WIDTHS}
    cases = ((group, n) for group in panel for n in WIDTHS)
    for (group, n), trial in zip(cases, record["trials"], strict=True):
        if trial["steps"] != dispatches(group, n):
            raise ValueError("wrong wave boundary")
        for (_, count), tokens in zip(group, trial["tokens"], strict=True):
            if len(tokens) != count:
                raise ValueError("incomplete generation")
            results[n].append(tokens)
    return results


def match_bursts(rows, outputs):
    """Find a single compatible width for each whole burst, never per request."""
    if any(len(streams) != len(rows) for streams in outputs.values()) or len(rows) % 4:
        raise ValueError("incomplete burst")
    return [{width for width, streams in outputs.items() if streams[i:i+4] == rows[i:i+4]}
            for i in range(0, len(rows), 4)]


def audit(model):
    stock = read(ROOT/"readout", "nvfp4-vllm")
    config = dict(identity(model), runtime=stock["runtime"], version=stock["version"],
                  cap=stock["cap"], autotune=True)
    runs = {arm: read(LOCKED/"waves", arm) for arm in ("control", "down")}
    verify_tactics(runs["control"]["tactics"], runs["down"]["tactics"],
                   read(ROOT/"stream/sites", "down")["swaps"])
    for arm, run in runs.items():
        if (any(run[k] != v for k, v in config.items()) or
                set(run["panels"]) != set(map(str, PANELS)) or
                run["tactics"] != read(LOCKED, arm)["tactics"]):
            raise ValueError("changed stock profile or algorithms")
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    total = Counter()
    seen = set()
    release = read(ROOT/"readout", "new-a")
    for seed in PANELS:
        panel = four_panel(model, seed)
        seen.update(tuple(x) for group in panel for x, _ in group)
        tasks = quality_rows(model, quality_seed=seed)
        labels = [task["id"] for pair in zip(*tasks, strict=True) for task in pair]
        trace = read(LOCKED, f"{seed}-traced")
        native = read(DATA, f"{model.name}-new-a" if seed == SEED else f"{seed}-new")
        expected = dict(release, worker=WORKER, layout="fp4-all", resident=6580, schedule=schedule_digest(panel))
        if (any(native[k] != v for k, v in expected.items() if k != "trials") or
                any(native[k] != config[k] for k in ("files", "gpu"))):
            raise ValueError("changed MuxRT deployment")
        ref = measure(panel, native["trials"], True)[1]

        def stock_rows(run):
            profile = dict(stock, schedule=schedule_digest(panel))
            if any(run[k] != v for k, v in profile.items() if k != "trials"):
                raise ValueError("different stock profile")
            return measure(panel, run["trials"], False)[1]

        observed = stock_rows(trace)
        untraced = [stock_rows(read(FOLDER, f"{seed}-stock"))]
        if seed == SEED:
            untraced.extend(stock_rows(read(root, "nvfp4-vllm"))
                            for root in (ROOT, ROOT/"reverse", ROOT/"readout"))
            untraced.append(stock_rows(read(DATA, "stock")))
        geometry = [len(dispatch_shape(group, steps)[0])
                    for group, steps in zip(panel, trace["steps"], strict=True)]

        def grade(tokens):
            grades, parsed = score(tok, *tasks, zip(tokens[::2], tokens[1::2], strict=True))
            passed = {tasks[j][i]["id"] for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}
            return passed, [a for pair in zip(*parsed, strict=True) for a in pair]

        correct, _ = grade(ref)
        total["native"] += len(correct)
        for arm, data in runs.items():
            outputs = unpack(panel, data["panels"][str(seed)])
            fixed = [t for trial in read(LOCKED, arm)["panels"][str(seed)]["trials"] for t in trial["tokens"]]
            if outputs[4] != fixed:
                raise ValueError("fixed control changed")
            base, answers = grade(fixed)
            if base != correct:
                raise ValueError("fixed control no longer matches native success set")
            if arm == "control":
                historical = set()
                for rows in untraced:
                    historical.update(grade(rows)[0])
                    matches = match_bursts(rows, outputs)
                    total["historical groups"] += len(matches)
                    total["compatible"] += sum(bool(match) for match in matches)
                    total["unambiguous"] += sum(len(match) == 1 for match in matches)
                total["historical misses"] += len(historical-correct)
            chosen = [outputs[geometry[i//4]][i] for i in range(len(labels))]
            total[arm, "trace"] += sum(a != b for a, b in zip(chosen, observed, strict=True))
            total[arm, "trace answers"] += sum(a != b for a, b in zip(grade(chosen)[1], grade(observed)[1], strict=True))
            union, common = set(), set(base)
            for width, rows in outputs.items():
                passed, text = grade(rows)
                union.update(passed)
                common.intersection_update(passed)
                first = sum(a[0] != b[0] for a, b in zip(rows, fixed, strict=True))
                changed = sum(a != b for a, b in zip(text, answers, strict=True))
                streams = sum(a != b for a, b in zip(rows, fixed, strict=True))
                for key, count in (("correct", len(passed)), ("first", first), ("answers", changed),
                                   ("streams", streams), ("lost", len(base-passed)), ("gained", len(passed-base))):
                    total[arm, width, key] += count
                for i, label in enumerate(labels):
                    if label in passed ^ base:
                        j = next(j for j, (a, b) in enumerate(zip(rows[i], fixed[i], strict=True)) if a != b)
                        total[arm, "changes at", j] += 1
                        print(arm, seed, width, label, "gain" if label in passed else "loss", j)
            if arm == "control":
                total["unreproduced successes"] += len(historical-union)
            total[arm, "union"] += len(union)
            total[arm, "common"] += len(common)
            total[arm, "missing"] += len(union-correct)
            print(arm, seed, "missed by native", sorted(union-correct))
    if len(seen) != 256:
        raise ValueError("reused prompt")
    print({k: v for k, v in total.items() if isinstance(k, str)})
    for arm in runs:
        for width in WIDTHS:
            print(arm, width, {k[2]: v for k, v in total.items() if k[:2] == (arm, width)})
        print(arm, {k[1:]: v for k, v in total.items() if k[0] == arm and k[1] not in WIDTHS})
    if total["control", "trace"] or total["unreproduced successes"]:
        raise ValueError("controlled dispatch did not reproduce observed results")
    if total["down", "common"] != total["native"] or total["down", "missing"]:
        raise ValueError("down-only intervention did not preserve the fixed success set")
    return total


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
