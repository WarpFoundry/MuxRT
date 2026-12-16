"""Validate native KV progress and compare all token IDs across arrival modes."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

from check_four import ROOT, SEED, identity, measure
from four_arrivals import FOLDER, MODES, PANELS, arrivals, four_panel, read, schedule_digest

DATA = FOLDER/"locked/native"


def audit_row(row, prompt, mode):
    mixed, cap = MODES[mode]
    limit = 320 if mixed else cap or 1024
    cached = emitted = 0
    previous = row["accepted"]
    for i, (phase, tokens, width, start, end, layer, actual) in enumerate(row["trace"]):
        if not (previous <= start < end and 1 <= width <= 4 and layer is None):
            raise ValueError("invalid timeline")
        previous = end
        if phase == "reserve_pages":
            if i or not mixed or prompt <= limit or tokens or actual:
                raise ValueError("invalid reservation")
            continue
        if cached < prompt:
            remaining = prompt-cached
            turns = (remaining+limit-1)//limit
            cached += (remaining+turns-1)//turns
            expected = "prefill"
        else:
            cached += 1
            expected = "decode"
        if phase != expected or actual != cached or tokens != int(cached >= prompt):
            raise ValueError("invalid token or KV progress")
        emitted += tokens
    if emitted != 64 or len(row["tokens"]) != 64:
        raise ValueError("incomplete generation")


def audit_trial(group, trial, index, mode):
    steps = defaultdict(list)
    output = []
    for j, ((ids, count), row) in enumerate(zip(group, trial["rows"], strict=True)):
        if row["id"] != 4*index+j+1 or count != 64:
            raise ValueError("unexpected request")
        audit_row(row, len(ids), mode)
        for event in row["trace"]:
            steps[event[3]].append(event)
        output.append(row["tokens"])
    combined = 0
    for events in steps.values():
        if any(e[2] != len(events) for e in events):
            raise ValueError("inconsistent dispatch width")
        if {"prefill", "decode"} <= {e[0] for e in events}:
            if mode != "mixed":
                raise ValueError("unexpected mixed dispatch")
            combined += 1
    return output, combined


def audit(model):
    base = read(ROOT/"readout", "new-a")
    if any(base[k] != v for k, v in identity(model).items()):
        raise ValueError("unexpected model or device")
    totals = defaultdict(Counter)
    for seed in PANELS:
        waves = arrivals(model, seed)
        panel = four_panel(model, seed)
        release = base if seed == SEED else read(FOLDER, f"{seed}-release")
        settings = dict(base, schedule=schedule_digest(panel))
        if any(release[k] != v for k, v in settings.items() if k != "trials"):
            raise ValueError("changed reference")
        original = measure(panel, release["trials"], True)[1]
        for mode, (mixed, chunk) in MODES.items():
            run = read(DATA, f"{seed}-{mode}")
            expected = dict(settings, mixed=mixed, chunk=chunk, arrival_widths=waves, arrival_gap_ms=10)
            if any(run[k] != v for k, v in expected.items() if k != "trials"):
                raise ValueError("changed deployment or arrivals")
            stats = Counter()
            for i, (group, trial) in enumerate(zip(panel, run["trials"], strict=True)):
                output, combined = audit_trial(group, trial, i, mode)
                accepted = [row["accepted"] for row in trial["rows"]]
                if any((b-a >= 9000) != (j == waves[i]) for j, (a, b) in
                       enumerate(zip(accepted, accepted[1:]), 1)):
                    raise ValueError("observed arrival gap differs from prescribed waves")
                stats["combined"] += combined
                stats["mixed_groups"] += int(combined > 0)
                stats["groups"] += 1
                for j, tokens in enumerate(output):
                    ref = original[4*i+j]
                    stats["tokens"] += len(tokens)
                    stats["changed"] += int(tokens != ref)
                    stats["first"] += int(tokens[0] != ref[0])
            print(seed, mode, dict(stats))
            totals[mode].update(stats)
    for mode, stats in totals.items():
        print(mode, dict(stats))
    if not totals["mixed"]["combined"] or any(s["changed"] for s in totals.values()):
        raise SystemExit("mixed replay missing or output changed")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
