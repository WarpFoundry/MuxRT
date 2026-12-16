"""Collect GPU activity inside real prompt streaming windows on CUDA 13."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from client_burst import service, streamed
from corpus_likelihood import passages
from staggered_panel import identity, schedule_digest


def panel(model, tokens=17):
    groups = {128: [], 512: []}
    for _, _, length, ids, _ in passages(model):
        if length == 512:
            for size, prompts in groups.items():
                prompts.append(ids[:size])
    return [[(ids, tokens) for ids in prompts[j:j+width]]
            for width in (1, 4) for prompts in groups.values() for j in (0, 1, 2)]


def capture(model, out, library, binary, first_only=False):
    tokens = 1 if first_only else 17
    cases = panel(model, tokens)
    report = dict(identity(model), schedule=schedule_digest(cases), trials=[],
                  engine="muxrt" if binary else "vllm")
    out.mkdir()
    if library:
        os.environ.update(CUDA_INJECTION64_PATH=str(library.resolve()),
                          MUXRT_TRACE_DIR=str(out.resolve()), MUXRT_TRACE_MEMORY="1")
    elif "CUDA_INJECTION64_PATH" in os.environ:
        raise ValueError("control requires a clean CUDA environment")
    with TemporaryDirectory() as tmp, service(model, binary, Path(tmp), report, fixed_tokens=tokens) as proc:
        key = 0
        for case in cases:
            trial = dict(width=len(case), size=len(case[0][0]))
            rows = streamed(proc, model, case, key, clock=trial)
            trial.update(rows=rows, end=trial["start"] + max(r["ns"][-1] for r in rows))
            report["trials"].append(trial)
            key += len(case)
        if library:
            streamed(proc, model, cases[-1], key)
            sleep(0.4)
    (out / "client.json").write_text(json.dumps(report) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("model", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--first-only", action="store_true", help="stop each request after one output token")
    capture(**vars(parser.parse_args()))
