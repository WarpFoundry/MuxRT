"""Check aligned span writes against scalar writes, production streams and vLLM."""
from argparse import ArgumentParser
from pathlib import Path

from check_prefill_pack import DATA, WORKER, audit, check, schedule, standalone

SPAN = DATA/"span"
BINARY = "b961072b35c84037c2be4d2420923426a67393b473b23b33e257398b682d4d52"


def kernels():
    grid = [(n, 0, 0) for n in (240, 241, 256, 511, 512, 513, 768, 960)]
    grid += [(16, 960, 0), (960, 16, 0), (375, 384, 0), (384, 384, 256),
             (156, 157, 0), (65, 81, 0), (207, 192, 0), (128, 128, 0), (1, 95, 0),
             (511, 513, 0), (960, 960, 0), (64, 80, 255), (255, 256, 513), (128, 122, 768)]
    savings = []
    for shape, line in zip(grid, (SPAN/"store.txt").read_text().splitlines(), strict=True):
        a, b, start, old, new = line.split()
        if shape != (int(a), int(b), int(start)) or not 0 < float(new) < float(old):
            raise ValueError(f"unexpected kernel result at {shape}")
        savings.append(100*(1-float(new)/float(old)))
    print("kernel time reduction (%)", min(savings), max(savings))


def verify(mode, model):
    failures = check(mode, model)
    panel = schedule(model, False)
    control, reference = audit(mode, "vllm-0", panel)
    rates, streams = audit(mode, "timing-final", panel, candidate=SPAN, worker=BINARY, bf16_cap=256)
    print(mode, "paired BF16 stores", rates)
    if streams != reference:
        raise ValueError("timing responses differ")
    for field in ("incoming_tokens_per_s", "ongoing_tokens_per_s"):
        if rates[field] <= control[field]:
            raise ValueError(f"no gain over vLLM in {field}")
    for holdout in ([False, True] if mode == "nvfp4" else [False]):
        tasks = schedule(model, True, holdout=holdout)

        def outputs(path, worker):
            folder = path/"holdout" if holdout else path
            return audit(mode, "quality-final", tasks, candidate=folder, worker=worker, bf16_cap=256)[1]

        if outputs(SPAN, BINARY) != outputs(DATA, WORKER):
            raise ValueError("changed quality stream")
    standalone(panel, folder=SPAN, mode=mode, prefix=mode+"-", baseline=WORKER, candidate=BINARY)
    return failures


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bf16", "nvfp4"))
    parser.add_argument("model", type=Path)
    parser.add_argument("--require-parity", action="store_true")
    args = parser.parse_args()
    kernels()
    if verify(args.mode, args.model) and (args.mode == "bf16" or args.require_parity):
        raise SystemExit("missed an answer solved by a vLLM control")
