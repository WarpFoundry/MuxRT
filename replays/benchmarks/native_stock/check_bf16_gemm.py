"""Check the experimental two-projection cuBLAS path against the frozen BF16 runs."""
import argparse
import json
from pathlib import Path

from check_layer_trace import audit, check, fixture, read, score


def compare(root):
    return compare_worker(root, "e60cbe72ad47291f24c296b6cb1fb2f8a1ec877e81ab28c7b911be5a45e4313d")


def compare_worker(root, worker, prefix=""):
    trace = root.parent/"layer-trace"
    previous = check(trace)
    phase = read(root, prefix+"phase")
    panel = read(root, prefix+"panel")
    native = read(trace, "native-a")
    ref = dict(native, worker=worker, trials=phase["trials"])
    rates = audit(phase, False, ref, native["gpu"], fixture("native"))
    if (panel["worker"] != worker or panel["files"] != native["files"]
            or panel["version"] != native["version"] or len(panel["extra"]) != 5):
        raise ValueError("different checkpoint or engine")
    results = {}
    for index, (key, prior) in enumerate(previous["scores"].items()):
        folder, name = [("channel", "labels"), ("half", "held-labels"),
                        ("layer-trace", "fresh-labels")][index//2]
        labels = read(root.parent/folder, name)
        part = ([panel]+panel["extra"])[index]
        default = read(trace, "observe-panel" if index < 4 else "fresh-observe")
        baseline = ([default]+default["extra"])[index if index < 4 else index-4]
        if part["panel"] != labels[key.split("-")[-1]] or baseline["panel"] != part["panel"]:
            raise ValueError("changed questions")
        stats = score(labels, part["quality"], baseline["quality"])
        results[key] = dict(gemm=stats["correct"], default=prior["observe"],
                            changed=stats["changed_from_bf16"], invalid=stats["invalid"])
    return dict(rates=rates, scores=results,
                quality_pass=all(s["gemm"] >= s["default"] for s in results.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(compare(parser.parse_args().root), indent=2))
