"""Alternate one-token service calls between two independently admitted CUDA workers."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from client_burst import service
from prefill_timeline import run
from staggered_panel import identity


def compare(base, candidate, model, output):
    info = [{}, {}]
    report = dict(identity(model), plans=info, samples=[])
    with ExitStack() as stack:
        procs = []
        for binary, plan in zip((base, candidate), info):
            tmp = Path(stack.enter_context(TemporaryDirectory()))
            proc = stack.enter_context(service(model, binary, tmp, plan))
            procs.append(proc)
            run(proc, model, 1, 96, "load")
        a, b = info
        if a["worker"] == b["worker"] or dict(a, worker=b["worker"]) != b:
            raise ValueError("expected distinct workers with matching plan settings")
        sizes = (72, 96, 128, 160, 192, 224, 256)
        for i in range(44):
            for n in (sizes if i % 2 else reversed(sizes)):
                first = i % 2
                pair = [None, None]
                for index in (first, 1-first):
                    pair[index] = run(procs[index], model, 1, n, f"{i}-{n}")
                if pair[0]["tokens"] != pair[1]["tokens"]:
                    raise ValueError("output changed")
                if i >= 4:
                    report["samples"].append(dict(length=n, first=first, tokens=pair[0]["tokens"],
                                                  ns=[t["end"]-t["start"] for t in pair]))
    output.write_text(json.dumps(report)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "candidate", "model", "output"):
        parser.add_argument(name, type=Path)
    compare(**vars(parser.parse_args()))
