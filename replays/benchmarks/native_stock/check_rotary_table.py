"""Compare rotary table deployment with previous streams and same-policy vLLM."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from check_deployed_reduction import DATA, BINARY, FOLDER, audit, schedule, read, verify
from check_prefill_pack import DATA as PREFILL

TABLE = PREFILL/"rope"
WORKER = "e2837f75ba9aad29239a7d63525f0ff22cbd0654f76d504fb255ba14ec0ffd9b"
GRANTS = {"bf16": (11293, 11278), "nvfp4": (5728, 5712)}



def kernel():
    rows = iter((TABLE/"decode.txt").read_text().splitlines())
    for width in (1, 2):
        samples = []
        for repeat in range(1, 21):
            n, i, old, new = next(rows).split()
            if (int(n), int(i)) != (width, repeat) or not (float(old) > 0 and float(new) > 0):
                raise ValueError("invalid decode sample")
            samples.append((float(old), float(new)))
        print("rows", width, "36 rotary calls, median us", list(map(median, zip(*samples))))
    if next(rows, None) is not None:
        raise ValueError("unexpected decode sample")


def compare(mode, model, *, candidate=None):
    before, after = GRANTS[mode]
    runs = [(DATA, BINARY, before), (TABLE, WORKER, after)]
    if candidate:
        runs.append(candidate)
    for quality, held in ((False, False), (True, False), (True, True)):
        panel = schedule(model, quality, holdout=held)
        name = "quality-final" if quality else "timing-final"
        outputs = []
        for folder, binary, budget in runs:
            path = folder/"holdout" if held else folder
            data = read(path, mode+"-"+name)
            config = {k: v for k, v in data.items() if k not in ("worker", "resident", "trials")}
            if not outputs:
                previous = config
            elif config != previous:
                raise ValueError("run configuration changed")
            metrics, tokens = audit(mode, name, panel, candidate=path, worker=binary,
                                    bf16_cap=256, resident=budget)
            outputs.append(tokens)
        if any(stream != outputs[0] for stream in outputs[1:]):
            raise ValueError("changed token stream")
        if not quality:
            settings = dict(controls=FOLDER, full_reduction=True) if mode == "bf16" else {}
            rates, reference = audit(mode, "vllm-0", panel, **settings)
            print(mode, "resident MiB", [run[2] for run in runs], "current", metrics, "vLLM", rates)
            if outputs[-1] != reference or any(metrics[k] <= rates[k] for k in
                                             ("incoming_tokens_per_s", "ongoing_tokens_per_s")):
                raise ValueError("timing tokens or throughput failed")
        else:
            print("independent" if held else "original", "unchanged streams", 2*len(panel))
    # All IDs match. Keep the previous per-item vLLM gates, including
    # the known misses on the NVFP4 checkpoint.
    print("Previous worker and per-item control checks")
    verify(mode, model)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=tuple(GRANTS))
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    kernel()
    compare(args.mode, args.model)
