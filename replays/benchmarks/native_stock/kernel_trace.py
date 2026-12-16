"""Capture matched BF16 bursts using the stock client and CUDA 13 injection."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns, sleep

from client_burst import burst, service
from staggered_panel import four_panel, identity


def capture(model, out, library, binary):
    panel = four_panel(model, 408024)
    report = dict(identity(model), trials=[], engine="muxrt" if binary else "vllm")
    out.mkdir()
    os.environ.update(CUDA_INJECTION64_PATH=str(library.resolve()),
                      MUXRT_TRACE_DIR=str(out.resolve()))
    with TemporaryDirectory() as tmp, service(model, binary, Path(tmp), report) as proc:
        key = 0
        for width in (1, 4):
            for size in (128, 512):
                case = [((ids * ((size + len(ids) - 1) // len(ids)))[:size], count) for ids, count in panel[0][:width]]
                assert all(len(ids) == size for ids, _ in case)
                for n in (17, 1, 17, 17, 1):
                    start = monotonic_ns()
                    row = burst(proc, model, case, n, key)
                    end = monotonic_ns()
                    report["trials"].append(dict(width=width, size=size, n=n,
                                                 start=start, end=end, **row))
                    key += width
        burst(proc, model, case, 17, key)
        sleep(0.4)
    (out / "client.json").write_text(json.dumps(report) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("--binary", type=Path)
    capture(**vars(parser.parse_args()))
