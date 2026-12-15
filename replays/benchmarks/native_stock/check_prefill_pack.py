"""Compare fused prefill with the previous worker and archived vLLM runs."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from check_decode_width import CURRENT, STABLE, audit, quality, read, schedule, schedule_digest

DATA = STABLE.parent/"prefill-pack"
WORKER = "9d42bcb98b2a63c720984bd3560dfb38b99acec7f5c172bfdac2b9033c96fc09"


def standalone(panel, *, folder=DATA, mode="nvfp4", prefix="", baseline=CURRENT, candidate=WORKER):
    solo = [[b] for _, b in panel]
    ref = read(folder, mode+"-timing-final")
    tokens = None
    for arm in ("base1", "trial1", "trial2", "base2"):
        run = read(folder, prefix+arm)
        expected = baseline if arm.startswith("base") else candidate
        if (run["worker"] != expected or run["schedule"] != schedule_digest(solo)
                or run["mixed"] or run["chunk"] or run["slice_ms"]
                or any(run[k] != ref[k] for k in ("files", "gpu", "device", "tokenizer", "layout", "resident"))):
            raise ValueError("invalid solo configuration")
        elapsed = []
        streams = []
        for (row,), ((ids, length),) in zip(run["trials"], solo, strict=True):
            phase, count, width, start, end, _, cached = row["trace"][0]
            if ((phase, count, width, cached) != ("prefill", 1, 1, len(ids))
                    or len(row["tokens"]) != length or not row["accepted"] <= start < end):
                raise ValueError("invalid solo trace")
            elapsed.append((end-row["accepted"])/1000)
            streams.append(row["tokens"])
        if tokens is not None and streams != tokens:
            raise ValueError("solo output changed")
        tokens = streams
        print(arm, "median TTFT (ms)", median(elapsed))


def check(mode, model):
    panel = schedule(model, False)
    control, reference = audit(mode, "vllm-0", panel)
    print(mode, "vLLM", control)
    for folder, worker in ((STABLE, CURRENT), (DATA, WORKER)):
        metrics, streams = audit(mode, "timing-final", panel, candidate=folder,
                                 worker=worker, bf16_cap=256)
        if streams != reference:
            raise ValueError("timing tokens differ from vLLM")
        print(folder.name, metrics)
    failures = set()
    for holdout in ([False, True] if mode == "nvfp4" else [False]):
        tasks = schedule(model, True, holdout=holdout)

        def outputs(folder, worker):
            path = folder/"holdout" if holdout else folder
            return audit(mode, "quality-final", tasks, candidate=path, worker=worker, bf16_cap=256)[1]

        if outputs(STABLE, CURRENT) != outputs(DATA, WORKER):
            raise ValueError("fusion changed quality tokens")
        # Identical full streams imply identical item grades against every control.
        failures.update(quality(mode, model, STABLE, CURRENT, holdout))
    if mode == "nvfp4":
        standalone(panel)
    return failures


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bf16", "nvfp4"))
    parser.add_argument("model", type=Path)
    parser.add_argument("--require-parity", action="store_true")
    args = parser.parse_args()
    if check(args.mode, args.model) and (args.mode == "bf16" or args.require_parity):
        raise SystemExit("missed an answer solved by a vLLM control")
