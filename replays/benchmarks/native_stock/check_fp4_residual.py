"""Compare NVFP4 skip rounding with production and all six vLLM controls."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

from check_rms_trees import controls
from check_short_fp4 import RESULT, NEW, GRANTS, audit, quality_rows, read, schedule, score

FOLDER = RESULT/"residual"
WORKERS = {
    "production": NEW,
    "bf16": "35615b3c4508ac399287bccb010ee4c8d57c0f854b3151c3e87b4a2a6ea13d78",
    "fp32": "a1b52768f14c7faa4f3d541bb86101f267c07dc594ee38058fea621bb54a892c",
}


def evaluate(model, held):
    panel = schedule(model, True, holdout=held)
    tasks = quality_rows(model, holdout=held)
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))

    def passed(rows):
        correct = score(tok, *tasks, rows)[0]
        ids = {column[i]["id"] for column, grades in zip(tasks, correct, strict=True)
               for i, ok in enumerate(grades) if ok}
        return list(map(sum, correct)), ids

    required = set().union(*(passed(rows)[1] for _, _, rows in controls(panel, held)))
    path = Path("holdout") if held else Path()
    old = read(RESULT/path, "nvfp4-quality-final")
    for key, worker in WORKERS.items():
        folder = (RESULT if key == "production" else FOLDER/key)/path
        record = read(folder, "nvfp4-quality-final")
        if any(old[k] != record[k] for k in old if k not in ("worker", "trials")):
            raise ValueError("execution configuration changed")
        _, rows = audit("nvfp4", "quality-final", panel, candidate=folder,
                        worker=worker, resident=GRANTS["nvfp4"])
        grades, solved = passed(rows)
        if key == "production":
            baseline = solved
        print("independent" if held else "original", key, grades,
              "control misses", sorted(required-solved),
              "lost", sorted(baseline-solved), "gained", sorted(solved-baseline))
        yield grades, required-solved, baseline-solved


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    for held in (False, True):
        list(evaluate(args.model, held))
