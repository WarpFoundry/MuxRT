"""Compare the attention-only and attention plus projection probes."""
from argparse import ArgumentParser
from pathlib import Path

from check_dual_plan import ROOT, reference, evaluate, timing
from check_pack_sites import DATA, WORKERS, inspect

FOLDER = ROOT/"attention"
ATTENTION = "83122f8ba443e5fea8f8bb3d7161829d550137310b67c4524411a772227d76e2"
PROJECTION = "3d12cd6d5ed07c354120d41b3725b30aeececdbb23e658efb059dccf76f5cc04"


def compare(mode, model, folder, worker):
    serial, expected = reference(mode, model)
    print(folder.name)
    changed, _ = evaluate(mode, serial, expected, "", worker, True, folder)
    faster = timing(mode, model, folder, worker)
    return not changed and faster


def quality(model, folder, worker):
    def runs(path, panel):
        yield "release", WORKERS["release"], DATA/"release"/path
        yield folder.name, worker, folder/path

    misses = [inspect(model, held, runs)[0] for held in (False, True)]
    return not any(misses)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bf16", type=Path)
    parser.add_argument("nvfp4", type=Path)
    args = parser.parse_args()
    results = [
        compare("bf16", args.bf16, FOLDER, ATTENTION),
        compare("bf16", args.bf16, FOLDER/"projection", PROJECTION),
        compare("nvfp4", args.nvfp4, FOLDER, ATTENTION),
        quality(args.nvfp4, FOLDER, ATTENTION),
    ]
    if not all(results):
        raise SystemExit("Mixed projection or quality retention remains open")
