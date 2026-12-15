"""Validate the ten-warp ABBA replay, including warmup output IDs."""
from statistics import median

from check_answer_likelihood import FOLDER, read
from check_short_fp4 import NEW, RESULT as BASE
from check_serial import measure, rates, serial_panel
from tail_replay import prompts

RESULT = FOLDER.parent/"ten-warps"
CANDIDATE = "1295ab875f0e4a9e4ff90ebd09359fd76eb26db7fc443b6a5d60c6ca51d8fc0b"


def audit(mode, runs, reverse=False):
    ref = read(FOLDER, mode+"-native")
    serial = read(FOLDER.parent, mode+"-native")
    shapes = [[len(ids) for ids in pair] for pair in prompts(serial["tokenizer"])]
    expected = None
    times = {1: [[], []], 2: [[], []]}
    for run, arm in zip(runs, (0, 1, 1, 0), strict=True):
        arm ^= int(reverse)
        if (run["worker"] != (NEW, CANDIDATE)[arm] or len(run["trials"]) != 7
                or any(run[k] != ref[k] for k in ("layout", "plugin", "bf16_reduction"))):
            raise ValueError("unexpected worker or deployment")
        for repeat, rows in enumerate(run["trials"]):
            if [r[0] for r in rows] != shapes or any(len(s) != len(ids) or t <= 0 for s, ids, t in rows):
                raise ValueError("different batch or incomplete result")
            tokens = [r[1] for r in rows]
            if expected is None:
                expected = tokens
            if expected != tokens:
                raise ValueError("first tokens changed")
            if repeat:
                for width in times:
                    times[width][arm].append(sum(t for s, _, t in rows if len(s) == width))
    for width, values in times.items():
        before, after = map(median, values)
        print(mode, width, before, after, f"{100*(after/before-1):+.3f}%")
    return expected


def serial():
    old = read(BASE, "nvfp4-serial")
    panel = serial_panel(old["tokenizer"])
    expected = [r[-1] for r in measure(panel, old, True)]
    for name, worker in (("short", NEW), ("candidate", CANDIDATE)):
        run = read(RESULT, name+"-serial")
        if run["worker"] != worker or any(run[k] != v for k, v in old.items() if k not in ("worker", "trials")):
            raise ValueError("different serial deployment")
        rows = measure(panel, run, True)
        if [r[-1] for r in rows] != expected:
            raise ValueError("different serial tokens")
        print(name, "prompt, decode, client", rates(rows))


if __name__ == "__main__":
    for mode in ("bf16", "nvfp4"):
        tokens = audit(mode, read(RESULT, mode+"-ab"))
        if mode == "nvfp4" and tokens != audit(mode, read(RESULT, mode+"-ba"), True):
            raise ValueError("reversed order changed outputs")
    serial()
