"""Compare NVFP4 probabilities across scheduler budgets and vLLM artifacts."""
from argparse import ArgumentParser
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

from check_answer_likelihood import FOLDER, identity, metrics, prompts, read, validate
from check_nvfp4_reductions import BASE, CACHE
from check_short_fp4 import HOLDOUT, RESULT


def verified(raw, profile, expected):
    if profile != dict(expected, run_sha256=sha256(raw).hexdigest()):
        raise ValueError("different compiled artifact or run")
    return json.loads(raw)


def reference(arm, cap):
    name = f"{arm}-{cap}"
    stem = "stock" if name == "original-0" else name
    raw = gzip.decompress((FOLDER/f"nvfp4-{stem}.json.gz").read_bytes())
    expected = json.loads((CACHE/f"{name}.json").read_text())
    return verified(raw, read(FOLDER, "profile-"+name), expected)


def compare(a, b):
    pairs = list(zip(a, b, strict=True))
    return dict(changed=sum(x[0] != y[0] for x, y in pairs),
                native_only=sum(x[0] == x[1] != y[0] for x, y in pairs),
                stock_only=sum(y[0] == y[1] != x[0] for x, y in pairs))


def first_tokens(panel, arm, cap, a, b):
    suffix = {0: "-0", 128: "", 320: "-320"}[cap]
    controls = BASE if arm == "original" else CACHE
    trials = {}
    for held in (False, True):
        trials[held] = (
            read(RESULT/("holdout" if held else ""), "nvfp4-quality-final")["trials"],
            read(HOLDOUT/arm if held else controls, "nvfp4-quality-vllm"+suffix)["trials"])
    index = defaultdict(int)
    lost, changed = set(), [0, 0]
    pos = 0
    for held, column, key, _, answer in panel:
        i = index[held, column]
        index[held, column] += 1
        for j, run in enumerate((a, b)):
            mixed = trials[held][j][i][int(column == "lookup")]["tokens"][0]
            changed[j] += mixed != run[pos][0]
        if a[pos][0] != answer[0] == b[pos][0]:
            lost.add(key)
        pos += len(answer)
    print("first token changes vs mixed", changed, "stock-only first targets", sorted(lost))


def report(model):
    panel = list(prompts(model))
    base = read(FOLDER, "nvfp4-native")
    if identity(model)["files"] != base["files"]:
        raise ValueError("different supplied weights")
    for cap in (0, 128, 320):
        native = read(FOLDER, f"nvfp4-native-{cap}") if cap else base
        rows = native["rows"]
        if rows != base["rows"]:
            raise ValueError("native scores changed across budgets")
        print(cap, "MuxRT", metrics(rows), "vs default", compare(rows, base["rows"]),
              "changed rows", sum(x != y for x, y in zip(rows, base["rows"], strict=True)))
        for arm in ("original", "fresh"):
            stock = reference(arm, cap)
            validate("nvfp4", panel, native, stock, cap)
            first_tokens(panel, arm, cap, rows, stock["rows"])
            print(cap, arm, metrics(stock["rows"]), compare(rows, stock["rows"]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    report(parser.parse_args().model)
