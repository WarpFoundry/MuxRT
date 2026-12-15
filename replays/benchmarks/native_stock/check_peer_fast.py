"""Validate shared-weight dual-row BF16 kernels against the solo and paired controls."""
from argparse import ArgumentParser
from pathlib import Path

from check_peer_decode import FOLDER, PROBES, WORKERS, evaluate, reference

FAST = FOLDER/"fast"
DUAL = {
    "down": "a6c366ed29fa06ddc387ddc48ab932184d000459c6100f9db97db62ec626033b",
    "cached": "fae4e2f06cbefc0a3ef8a86d9c8d6b41c9245c2f2593996bc9f6c27abdac7e52",
}


def report(model):
    serial, expected = reference("bf16", model)
    def run(route, worker, folder):
        return evaluate("bf16", serial, expected, route, worker, False, folder)
    _, release = run("", WORKERS["release"], FOLDER/"default")
    previous, shared = run("shared", PROBES["shared"], FOLDER/"default")
    if previous:
        raise ValueError("shared reference changed")
    for key, worker in DUAL.items():
        changed, elapsed = run(key, worker, FAST)
        print(key, "interval reduction vs shared and release %",
              [round(100*(1-elapsed/t), 2) for t in (shared, release)])
        if changed or elapsed >= shared:
            raise ValueError("failed solo parity or shared-kernel improvement")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    report(parser.parse_args().model)
