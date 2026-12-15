"""Audit single-request phases, client elapsed times and exact output agreement."""
from argparse import ArgumentParser
from pathlib import Path
from random import Random

from check_deployed_reduction import FOLDER
from check_prefill_slice import ROOT, events, read
from check_window_workspace import CURRENT, DATA, GRANTS
from staggered_panel import identity, schedule_digest, serial_panel


def check_configuration(mode, panel, native, stock):
    base = read(DATA, mode+"-timing-final")
    control = read(FOLDER if mode == "bf16" else ROOT.parent/"staggered", mode+"-vllm-0")
    for run in (native, stock):
        if any(run[k] != base[k] for k in ("files", "gpu")) or run["schedule"] != schedule_digest(panel):
            raise ValueError("different checkpoint, GPU or prompts")
    if native["worker"] != CURRENT or native["resident"] != GRANTS[mode]:
        raise ValueError("unexpected worker or memory grant")
    for key, value in base.items():
        if key not in ("trials", "schedule", "mixed") and native[key] != value:
            raise ValueError("different native "+key)
    if native["mixed"] or native["chunk"] or native["slice_ms"] is not None:
        raise ValueError("unexpected native scheduling")
    if (any(stock[k] != control[k] for k in ("version", "cap", "chunked"))
            or stock["runtime"] != dict(control["runtime"], max_tokens=64)):
        raise ValueError("different vLLM setup")


def measure(panel, run, native, *, event_times=events):
    rows = []
    for i, (case, trial) in enumerate(zip(panel, run["trials"], strict=True), 1):
        (ids, count), = case
        row, = trial
        if native:
            if any(step[2] != 1 for step in row["trace"]):
                raise ValueError("unexpected batch")
            times = event_times(row, len(ids), count)
        else:
            times = row["times"]
        ttft = times[0]-row["accepted"]
        decode = times[-1]-times[0]
        wall = row["wall_us"]
        if (row["id"] != i or count != 64 or len(row["tokens"]) != count or len(times) != count
                or ttft <= 0 or any(a >= b for a, b in zip(times, times[1:]))
                or wall < ttft+decode):
            raise ValueError("invalid serial timing")
        rows.append((len(ids), ttft, decode, wall, row["tokens"]))
    return rows


def rates(rows):
    n = len(rows)
    return [round(x, 2) for x in (
        sum(r[0] for r in rows)*1e6/sum(r[1] for r in rows),
        n*63e6/sum(r[2] for r in rows),
        n*64e6/sum(r[3] for r in rows))]


def paired_interval(native, stock, field):
    # Keep both orders of a prompt together in each resampled pair.
    def sums(rows):
        return [rows[i][field]+rows[-1-i][field] for i in range(len(rows)//2)]
    a, b = sums(native), sums(stock)
    rng = Random(269)
    gains = []
    for _ in range(5000):
        picks = rng.choices(range(len(a)), k=len(a))
        gains.append(100*(sum(b[i] for i in picks)/sum(a[i] for i in picks)-1))
    gains.sort()
    return round(gains[125], 2), round(gains[-126], 2)


def verify(mode, model, folder):
    native, stock = (read(folder, mode+"-"+arm) for arm in ("native", "vllm"))
    if identity(model)["files"] != native["files"]:
        raise ValueError("supplied checkpoint differs")
    panel = serial_panel(native["files"]["tokenizer.json"])
    check_configuration(mode, panel, native, stock)
    a, b = measure(panel, native, True), measure(panel, stock, False)
    print(mode, "prompt, decode, client output tokens/s")
    for label, rows in (("MuxRT", a), ("vLLM", b)):
        print(label, "both", rates(rows), "forward", rates(rows[:16]), "reverse", rates(rows[16:]))
        print(label, "changed on repeat", [i for i in range(16) if rows[i][-1] != rows[-i-1][-1]])
    print("paired 95% gain intervals", [paired_interval(a, b, j) for j in (1, 2, 3)])
    changed = []
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        if x[-1] != y[-1]:
            first = next(j for j, pair in enumerate(zip(x[-1], y[-1])) if pair[0] != pair[1])
            changed.append((i, x[0], first))
    print("trial, length, first different token", changed)
    if changed:
        raise SystemExit("timing is diagnostic because generated tokens differ")
    if any(x <= y for x, y in zip(rates(a), rates(b))):
        raise SystemExit("missing single-request throughput improvement")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=tuple(GRANTS))
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    verify(args.mode, args.model, DATA/"serial")
