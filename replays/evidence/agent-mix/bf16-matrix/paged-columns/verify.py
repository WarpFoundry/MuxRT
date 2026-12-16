"""Audit native BF16 worker swaps and compare generated IDs between experiments."""
from argparse import ArgumentParser
from pathlib import Path

from check_client_burst import read
from check_native_burst import check


def verify(gqa, mha, dense, moe):
    root = Path(__file__).resolve().parent
    profiles = Path("extensions/dense-cuda")
    workers, outputs = {}, {}

    def panel(name, model, profile, before, after, paged=True, budget=5328):
        path = root / name
        print(name)
        ids = check(path, model, profiles / profile / "plugin.json", budget, 20261229, 4)
        if model in outputs and outputs[model] != ids:
            raise ValueError(f"output changed between experiments for {model}")
        outputs[model] = ids
        for tag, label in (("a", before), ("b", after)):
            record = read(path, tag)
            if ("paged_kv_dtype" in record) != paged:
                raise ValueError(f"unexpected attention implementation in {name}")
            worker = record["worker"]
            if workers.setdefault(label, worker) != worker:
                raise ValueError(f"worker differs across checkpoints for {label}")

    panel("full-gqa", gqa, "qk-norm", "original", "compact", False, 2884)
    panel("full-mha", mha, "plain", "original", "compact", False)
    panel("paged-explicit", dense, "plain", "original", "compact")
    for suffix, model, profile in (("dense", dense, "plain"), ("moe", moe, "qk-moe")):
        panel("direct-" + suffix, model, profile, "auto", "direct")
        panel("shared-" + suffix, model, profile, "auto", "shared")
    if len(set(workers.values())) != len(workers):
        raise ValueError("expected distinct builds")
    print("Verified", len(outputs), "checkpoints and", len(workers), "worker builds")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("gqa", "mha", "dense", "moe"):
        parser.add_argument(field, type=Path)
    verify(**vars(parser.parse_args()))
