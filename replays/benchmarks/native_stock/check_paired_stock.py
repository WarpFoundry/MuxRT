"""Compare paired arrivals with stock vLLM and each engine's solo answers."""
from argparse import ArgumentParser
from pathlib import Path

from check_dual_plan import ROOT, timing
from check_mixed_native import NATIVE, WORKER
from check_peer_decode import ROOT as SERIAL, evaluate, mixed_times, paired_lengths, read, reference, schedule_digest

DATA = ROOT/"attention"/"mlp"
MLP = "bdebdf56f20f3eee6d80d7d97ddb3da2be53328075c7ccd168ed338d0d469d29"
OVERLAP = "beaa569183a64cf4a4a8380d648fdc66fcfa747dd45424e1f0c91a21b020fa6c"


def stock_panel(mode, panel):
    solo = read(SERIAL, mode+"-vllm")
    run = read(DATA, mode+"-vllm")
    if (run["schedule"] != schedule_digest(panel) or
            any(run[k] != v for k, v in solo.items() if k not in ("schedule", "trials"))):
        raise ValueError("different paired vLLM deployment")
    return run["trials"]


def measure(trials, panel, cap=None):
    incoming = elapsed = ongoing = 0
    streams = []
    for i, (trial, pair) in enumerate(zip(trials, panel, strict=True)):
        a, b = trial
        if not 240000 <= b["accepted"]-a["accepted"] <= 260000:
            raise ValueError("arrival offset outside tolerance")
        for j, (row, (ids, count)) in enumerate(zip(trial, pair, strict=True)):
            if cap:
                times = mixed_times(row, len(ids), cap, j and len(ids) > cap)
            else:
                times = row["times"]
            if (row["id"] != 2*i+j+1 or count != 64 or len(times) != count
                    or len(row["tokens"]) != count or times[0] <= row["accepted"]
                    or any(x >= y for x, y in zip(times, times[1:]))):
                raise ValueError("invalid timing or generation")
            if j:
                incoming += len(ids)
                elapsed += times[0]-row["accepted"]
            else:
                if not times[0] < b["accepted"] < times[-1]:
                    raise ValueError("no overlap with ongoing decode")
                ongoing += times[-1]-times[0]
            streams.append(row["tokens"])
    return (round(1e6*incoming/elapsed, 2), round(1e6*63*len(panel)/ongoing, 2)), streams


def differences(actual, baseline):
    return [(r//2, r%2, next(i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y))
            for r, (a, b) in enumerate(zip(actual, baseline, strict=True)) if a != b]


def report(mode, model):
    serial, expected = reference(mode, model)
    panel = paired_lengths(serial["tokenizer"])
    solo = [expected[tuple(ids)] for pair in panel for ids, _ in pair]
    baseline, stock = measure(stock_panel(mode, panel), panel)
    print(mode, "vLLM", baseline, "vs solo", differences(stock, solo))
    passed = True
    arms = [(NATIVE, WORKER)]
    if mode == "bf16":
        arms.extend([(DATA, MLP), (DATA/"overlap", OVERLAP)])
    for folder, worker in arms:
        changed, _ = evaluate(mode, serial, expected, "", worker, True, folder)
        rates, streams = measure(read(folder, mode)["trials"], panel, 256 if mode == "bf16" else 320)
        print(mode, folder.name, rates, "vs paired vLLM", differences(streams, stock))
        if changed and (folder != NATIVE or mode != "bf16"):
            raise ValueError("unexpected solo divergence")
        if folder == NATIVE:
            if any(x <= y for x, y in zip(rates, baseline, strict=True)):
                raise ValueError("paired throughput did not improve in both phases")
            if any(a != b and a != c for a, b, c in zip(streams, stock, solo, strict=True)):
                raise ValueError("native sequence differs from both references")
        else:
            matched = timing(mode, model, folder, worker)
            passed &= matched and all(x > y for x, y in zip(rates, baseline, strict=True))
    return passed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bf16", type=Path)
    parser.add_argument("nvfp4", type=Path)
    args = parser.parse_args()
    results = [report(mode, model) for mode, model in vars(args).items()]
    if not all(results):
        raise SystemExit("Experimental projections fall short of the timing requirements")
