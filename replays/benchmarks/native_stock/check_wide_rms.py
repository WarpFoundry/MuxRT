"""Audit paired NVFP4 RMS experiments against the installed engine and six vLLM controls."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

from check_auto_reduction import RESULT, GRANTS, identity, read
from check_rms_trees import controls
from check_staggered import audit, schedule, score
from staggered_panel import quality_rows

DATA = RESULT/"native-probe/libraries"
WORKERS = {
    "release": "cd76d2a9a5e5571bf651b915711cf58fdee5e49240eb7692f56f0e50b0a6dd8e",
    "wide": "5e6018247ab7ba7334c3edcd34bff93e2f40c7eaa787a0a34a1d592ddfe945ae",
}


def check(model, held, *, candidate="wide", worker_hash=WORKERS["wide"]):
    path = Path("holdout") if held else Path()
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    panel = schedule(model, True, holdout=held)
    tasks = quality_rows(model, holdout=held)
    previous = read(RESULT/path, "nvfp4-quality-final")
    refs = {name: pairs for name, _, pairs in controls(panel, held)}

    def passed(pairs):
        grades = score(tok, *tasks, pairs)[0]
        return {(j, i) for j, column in enumerate(grades) for i, ok in enumerate(column) if ok}

    def names(indices):
        return sorted({tasks[j][i]["id"] for j, i in indices})

    required = set().union(*(passed(pairs) for pairs in refs.values()))
    for key, worker in (("release", WORKERS["release"]), (candidate, worker_hash)):
        folder = DATA/key/path
        run = read(folder, "nvfp4-quality-final")
        if (run["version"] != "MuxRT math-preview"
                or any(run[k] != v for k, v in previous.items() if k not in ("trials", "worker", "version"))):
            raise ValueError("deployment changed beyond the worker")
        _, pairs = audit("nvfp4", "quality-final", panel, candidate=folder,
                         worker=worker, resident=GRANTS["nvfp4"])
        solved = passed(pairs)
        if key == "release":
            if pairs != [[r["tokens"] for r in trial] for trial in previous["trials"]]:
                raise ValueError("release changed free generation")
            baseline = solved
        misses = required-solved
        divergence = {}
        for name, ref in refs.items():
            for j, i in passed(ref)-solved:
                first = next(k for k, (a, b) in enumerate(zip(ref[i][j], pairs[i][j], strict=True)) if a != b)
                divergence.setdefault(first, set()).add((j, i))
        print("independent" if held else "original", key,
              "short and lookup", [sum(c == j for c, _ in solved) for j in range(2)],
              "misses", names(misses), "lost", names(baseline-solved), "gained", names(solved-baseline),
              "first divergence", {k: names(v) for k, v in divergence.items()})
        yield misses | (baseline-solved)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    if identity(args.model)["files"] != read(RESULT, "nvfp4-quality-final")["files"]:
        raise ValueError("different checkpoint")
    results = [list(check(args.model, held)) for held in (False, True)]
    if any(wide for _, wide in results):
        raise SystemExit("Wide RMS failed retention")
