"""Time one-token BF16 batches on the native service, with optional CUPTI 13."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from client_burst import service
from staggered_panel import identity


def run(proc, model, width, length, key):
    jobs = [dict(id=f"{key}-{j}", model=model.name, task="generate",
                 input=dict(input_ids=list(range(1+j, length+1+j)), max_new_tokens=1))
            for j in range(width)]
    packet = json.dumps(jobs, separators=(",", ":")).encode() + b"\n"
    start = perf_counter_ns()
    proc.stdin.write(packet)
    proc.stdin.flush()
    lines, arrivals = [], []
    for _ in jobs:
        lines.append(proc.stdout.readline())
        arrivals.append(perf_counter_ns()-start)
    end = start + arrivals[-1]
    replies = {row["id"]: row for row in map(json.loads, lines)}
    rows = [replies[j["id"]] for j in jobs]
    if any("error" in r or len(r["ok"]["token_ids"]) != 1 for r in rows):
        raise ValueError(rows)
    return dict(width=width, length=length, start=start, end=end, arrivals=arrivals,
                dispatch_ms=[r["first_dispatch_ms"] for r in rows],
                work_ms=[r["work_ms"] for r in rows],
                tokens=[r["ok"]["token_ids"][0] for r in rows])


def capture(binary, model, out, library, tiles):
    report = dict(identity(model), trials=[], traced=bool(library))
    out.mkdir()
    if library:
        os.environ.update(CUDA_INJECTION64_PATH=str(library.resolve()),
                          MUXRT_TRACE_DIR=str(out.resolve()), MUXRT_TRACE_MEMORY="1",
                          MUXRT_TRACE_API="1")
    elif "CUDA_INJECTION64_PATH" in os.environ:
        raise ValueError("control requires a clean CUDA environment")
    shapes = [(w, n) for w in (1, 4) for n in (96, 256, 512)]
    if tiles:
        shapes = [(1, n) for n in (72, 96, 128, 160, 192, 224, 256)]
    with TemporaryDirectory() as tmp, service(model, binary, Path(tmp), report) as proc:
        for i in range(24 if tiles else 8):
            for w, n in (shapes if i % 2 == 0 else reversed(shapes)):
                trial = run(proc, model, w, n, f"{i}-{w}-{n}")
                if i >= (4 if tiles else 2):
                    report["trials"].append(trial)
        if library:
            run(proc, model, 4, 512, "flush")
    (out / "client.json").write_text(json.dumps(report) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "model", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--tiles", action="store_true", help="repeat short single-prompt projections")
    capture(**vars(parser.parse_args()))
