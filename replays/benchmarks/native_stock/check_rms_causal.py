"""Check per-site prefill interventions against both archived endpoint workers."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from check_prefill_pack import DATA, WORKER, read
from check_rms_trees import audit, controls, first, native, quality_rows, schedule, score
from staggered_panel import schedule_digest

PROBE = "a79ec6695b66377cec7da3223167bd8144c9683a4488cbd468aa0d7915f1abe3"


def transitions(row, size, stops):
    changed = []
    for site, record in enumerate(row["sites"]):
        idx, n, codes, scales, offset = record
        expected = 1 if site == 70 and size >= 128 else size
        if (idx != site or n != expected or not 0 <= codes <= 2560*n
                or not 0 <= scales <= 160*n or not 0 <= offset <= n*2560
                or (offset == n*2560) != (codes == scales == 0)):
            raise ValueError("invalid intervention trace")
        if codes or scales:
            changed.append(site)
    if len(row["sites"]) != 71 or changed != [s for s, _ in row["steps"]]:
        raise ValueError("missing RMS site or intervention")
    flips = []
    first_flips = []
    previous = row["base"]
    for tokens in [previous, row["end"], *(step[1] for step in row["steps"])]:
        if (not 1 <= len(tokens) <= 64 or any(t in stops for t in tokens[:-1])
                or len(tokens) < 64 and tokens[-1] not in stops):
            raise ValueError("incomplete response")
    for site, token in row["steps"]:
        if token != previous:
            flips.append(site)
        if token[0] != previous[0]:
            first_flips.append(site)
        previous = token
    if previous != row["end"]:
        raise ValueError("endpoint mismatch")
    return changed, flips, first_flips


def check(model, result, holdout):
    name = "holdout" if holdout else "original"
    record = result[name]
    panel = schedule(model, True, holdout=holdout)
    tasks = quality_rows(model, holdout=holdout)
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    folder = DATA/"holdout" if holdout else DATA
    _, base = audit("nvfp4", "quality-final", panel, candidate=folder, worker=WORKER, bf16_cap=256)
    end = native(panel, holdout, "fma-16-8")
    refs = {key: pairs for key, _, pairs in controls(panel, holdout)}
    vllm = refs["fresh-128"]

    def grades(pairs):
        return score(tok, *tasks, pairs)[0]

    before, after = grades(base), grades(end)
    required = [grades(pairs) for pairs in refs.values()]
    if (record["panel"] != schedule_digest(panel) or first(end) != first(vllm)
            or after != grades(vllm)):
        raise ValueError("changed prompts or fresh vLLM comparison")
    stops = {tok.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}

    def trim(tokens):
        return tokens[:next((i+1 for i, t in enumerate(tokens) if t in stops), len(tokens))]

    counts = Counter()
    misses = [0]*72
    losses = [0]*72
    never = set()
    if len(record["rows"]) != 2*len(panel):
        raise ValueError("missing prompts")
    for k, row in enumerate(record["rows"]):
        i, j = divmod(k, 2)
        a, b = trim(base[i][j]), trim(end[i][j])
        if (row["base"], row["end"]) != (a, b):
            raise ValueError(f"standalone endpoints differ at {name} {k}")
        changed, flips, first_flips = transitions(row, len(panel[i][j][0]), stops)
        counts.update(dict(affected=bool(changed), interventions=len(changed), flips=len(flips),
                           changed=a != b, first_flips=len(first_flips), first_changed=a[0] != b[0],
                           restored=bool(flips) and a == b))
        outcome = before[j][i]
        grades_changed = []
        for site, tokens in row["steps"]:
            trial = list(base[i])
            trial[j] = tokens
            success = score(tok, [tasks[0][i]], [tasks[1][i]], [trial])[0][j][0]
            if success != outcome:
                grades_changed.append(site)
            outcome = success
        if outcome != after[j][i]:
            raise ValueError("endpoint score mismatch")
        counts.update(dict(grade_changes=len(grades_changed), gained=not before[j][i] and outcome,
                           lost=before[j][i] and not outcome))
        needed = any(g[j][i] for g in required)
        item = tasks[j][i]["id"]
        if not before[j][i] and needed and not grades_changed:
            never.add(item)
        passed = before[j][i]
        for limit in range(72):
            if limit-1 in grades_changed:
                passed = not passed
            misses[limit] += int(needed and not passed)
            losses[limit] += int(before[j][i] and not passed)
        if before[j][i] != after[j][i] or (not before[j][i] and needed):
            divergence = next((s for s, (x, y) in enumerate(zip(a, b)) if x != y), None)
            print(name, item, before[j][i], after[j][i], "first site", changed[:1],
                  "first output difference", divergence, "grade changes", grades_changed)
    print(name, counts, "unsolved across all limits", sorted(never))
    return misses, losses


def verify(result, model):
    ref = read(DATA, "nvfp4-timing-final")
    if result["worker"] != PROBE or any(result[k] != ref[k] for k in ("files", "gpu")):
        raise ValueError("different worker, GPU or weights")
    (a, x), (b, y) = [check(model, result, independent) for independent in (False, True)]
    print("Across both panels, minimum missed control instances", min(i+j for i, j in zip(a, b)))
    print("Limits preserving all previous successes", [k for k in range(72) if x[k]+y[k] == 0])
    return any(a[k]+b[k]+x[k]+y[k] == 0 for k in range(72))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--require-parity", action="store_true")
    args = parser.parse_args()
    if not verify(read(DATA/"causal", "run"), args.model) and args.require_parity:
        raise SystemExit("no common prefix preserved every production and control success")
