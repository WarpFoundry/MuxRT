"""Validate live projection interventions against the archived independent panel."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from tokenizers import Tokenizer

from check_prefill_pack import DATA, WORKER, read
from check_rms_trees import audit, controls, quality_rows, schedule

LIVE = DATA/"live"
PROBE = "cca4f96b9f0324f74bc20852b74ac171d4b83c5ae50e03b701c745e7ebc46f42"
ARMS = ([], [1], [3], [1, 3])


def validate(run, ref, tasks, down):
    if (run["worker"] != PROBE or run["vllm"] != "0.35.0"
            or any(run[k] != ref[k] for k in ("files", "gpu"))):
        raise ValueError("different weights, GPU or implementation")
    expected = [(task, patch) for task in tasks for patch in ARMS]
    cases = {}
    counts = Counter()
    for row, (task, patch) in zip(run["trials"], expected, strict=True):
        digest = sha256(json.dumps(task["tokens"]).encode()).hexdigest()
        if (row["item"] != task["id"] or row["patch"] != patch or row["prompt"] != digest
                or list(map(int, row["tactics"])) != [24, 19, 25, down]*35+[24, 0, 0, 4]
                or len(row["edits"]) != 144):
            raise ValueError("different task, intervention or tactic")
        for i, edits in enumerate(row["edits"]):
            site = i % 4
            if edits and (site not in (1, 3) or i >= 141 or (site == 3 and down == 17)):
                raise ValueError("unexpected mismatch")
            previous = -1
            for idx, native, external, oracle in edits:
                if (not previous < idx < 751*2560 or native == external
                        or any(not 0 <= word <= 65535 or word & 0x7f80 == 0x7f80
                               for word in (native, external, oracle))):
                    raise ValueError("invalid sparse difference")
                previous = idx
                if not patch:
                    counts[site] += 1
                    counts["native" if native == oracle else "external" if external == oracle else "neither"] += 1
        cases.setdefault(task["id"], []).append(row)
    expected_counts = {19: {1: 18, 3: 1583, "external": 1055, "native": 537, "neither": 9},
                       17: {1: 18, "external": 13, "native": 5}}
    if counts != expected_counts[down]:
        raise ValueError("unexpected projection counts")
    print("down tactic", down, "unpatched differences", counts)
    return cases


def check(model):
    change = read(LIVE, "change")
    if (change["count"] != 64 or change["original"] != 19 or change["replacement"] != 17
            or change["before"] != "394fc3268bb48f443f5dece9abf656c71ac11f86d8a655885489e84548602325"
            or change["after"] != "34420d5c526d91ae93c64002d92817745bfe51fb88c9278a55de9b82a1780b77"):
        raise ValueError("unexpected cache change")
    ref = read(DATA, "nvfp4-timing-final")
    panel = schedule(model, True, holdout=True)
    _, base = audit("nvfp4", "quality-final", panel, candidate=DATA/"holdout", worker=WORKER, bf16_cap=256)
    fresh = next(pairs for key, _, pairs in controls(panel, True) if key == "fresh-0")
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    stops = {tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}

    def trim(tokens):
        return tokens[:next((i+1 for i, t in enumerate(tokens) if t in stops), len(tokens))]

    tasks = quality_rows(model, holdout=True)[1]
    indices = [i for i, t in enumerate(tasks) if len(t["tokens"]) == 751]
    selected = [tasks[i] for i in indices]
    if len(indices) != 8 or any(i not in indices and a[1][0] != b[1][0]
                                for i, (a, b) in enumerate(zip(base, fresh, strict=True))):
        raise ValueError("changed scope of first-token disagreements")
    stream = validate(read(LIVE, "panel"), ref, selected, 19)
    static = validate(read(LIVE, "static"), ref, selected, 17)
    totals = [0]*5
    changed = []
    gained, lost = [], []
    later = []
    for i in indices:
        task = tasks[i]
        key = task["id"]
        native = trim(base[i][1])
        reference = trim(fresh[i][1])
        rows = stream[key]
        tokens = [row["tokens"] for row in rows]
        if tokens[0] != native or any(row["tokens"] != native for row in static[key]):
            raise ValueError("native endpoint changed")
        if any(row["edits"] != static[key][j%2]["edits"] for j, row in enumerate(static[key])):
            raise ValueError("inactive down patch changed projections")
        for j in range(2):
            if rows[j]["edits"][1::4] != static[key][j]["edits"][1::4]:
                raise ValueError("changing only down tactic changed unpatched attention")
        if tokens[1] != native or tokens[3][0] != reference[0]:
            raise ValueError("unexpected isolated attention response or combined first token")
        if tokens[3] != reference:
            later.append(i)
        if tokens[3] != native:
            changed.append(i)
        answers = []
        for t in tokens+[reference]:
            if trim(t) != t or not 1 <= len(t) <= 64 or (len(t) < 64 and t[-1] not in stops):
                raise ValueError("incomplete generation")
            text = tokenizer.decode(t, skip_special_tokens=False)
            answers.append(text.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip())
        if answers[2] == task["answer"] and answers[0] != task["answer"]:
            gained.append(i)
        if answers[0] == task["answer"] and answers[2] != task["answer"]:
            lost.append(i)
        for j, answer in enumerate(answers):
            totals[j] += int(answer == task["answer"])
        print(key, task["answer"], answers)
    if (totals != [2]*5 or gained != [2] or lost != [6] or later != [30]
            or changed != [2, 6, 10, 18, 22, 26, 30]):
        raise ValueError("unexpected quality comparison")
    print("correct", totals)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    check(parser.parse_args().model)
