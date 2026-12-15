"""Check default BF16 layer comparisons and score the two projection layouts."""
import argparse
import json
from pathlib import Path

from check_bf16_gemm import compare_worker
from check_layer_trace import read


def verify(root):
    expected = {key: [0, 0, 0.0] for key in "qkva"}
    if json.loads((root/"actual.json").read_text()) != [expected]*36:
        raise ValueError("192-token continuous trace diverged")
    if json.loads((root/"gate.json").read_text()) != [[0]*6]*36:
        raise ValueError("isolated norm, rotary or activation divergence")
    workers = {
        "gate": "fe2b1c1c29b36ea06a97e7e56e287780c1b8efb28098e74afca0da2b55a9269c",
        "joint": "d1f5a915867952b1b8d34d7a31eeefd33c0d1a0fd6b7c8fadc83c8619d26565a",
    }
    results = {}
    for name, worker in workers.items():
        stats = compare_worker(root, worker, name+"-")
        trial = read(root, name+"-phase")["trials"][0]
        stats["resident_mib"] = max(row["resident_mib"] for row in trial)
        stats["changed"] = sum(s["changed"] for s in stats["scores"].values())
        results[name] = stats
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(verify(parser.parse_args().root), indent=2))
