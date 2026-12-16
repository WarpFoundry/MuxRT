"""Check the archived mixed runs on the original GPU and checkpoints."""
from argparse import ArgumentParser
from pathlib import Path

from check_client_burst import read, measure_stream, intervals
from staggered_panel import identity, schedule_digest
from striped_residency import cases, ORDER

WORKERS = (
    "e56565b2d9d4ca5444ea1baa755eb2b874ec72d21a7c10c37eb3d3d3e8a72001",
    "acb4d3e487ba40e228eaf39abb180b9a53ba84616ed406dfc47b1f14c3a2e90f",
)


def verify(folder, bf16, nvfp4):
    runs = {name: read(folder, name) for name in ORDER}
    for tag, model in (("bf16", bf16), ("nvfp4", nvfp4)):
        panel = cases(model)
        common = dict(identity(model), schedule=schedule_digest(panel), sessions=2, work=16,
                      bf16_reduction="full" if tag == "bf16" else None,
                      plugin="f0ac766e339cc2afd18c535718282a29128cbd7f2171450f9b5dd1329ac66f6e")
        reference = None
        metrics = {}
        for name, run in runs.items():
            new = name.startswith("after")
            layout, resident = ("gate-cache-18", 9864)
            if tag == "nvfp4":
                layout, resident = ("fp4-qkv-striped", 5310) if new else ("fp4-qkv", 4627)
            actual = run[tag].copy()
            trials = actual.pop("trials")
            if actual != dict(common, layout=layout, resident=resident, worker=WORKERS[new]):
                raise ValueError((name, tag, "deployment mismatch"))
            rates, costs, tokens, _ = measure_stream(panel, trials, 2)
            if reference is None:
                reference = tokens
            if tokens != reference:
                raise ValueError((name, tag, "token mismatch"))
            metrics[name] = rates, costs
        for suffix in ("", "-reverse"):
            old, a = metrics["before"+suffix]
            new_rates, b = metrics["after"+suffix]
            for label, x, y, (lo, hi) in zip(("first", "decode", "total"), old, new_rates,
                                             intervals(a, b), strict=True):
                print(f"{tag}{suffix} {label} {x:.2f} -> {y:.2f} {100*(y/x-1):+.2f}% [{lo:.2f}, {hi:.2f}]")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("folder", "bf16", "nvfp4"):
        parser.add_argument(arg, type=Path)
    verify(**vars(parser.parse_args()))
