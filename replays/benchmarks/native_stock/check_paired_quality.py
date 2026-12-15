"""Count individual requests as well as distinct tasks across the quality controls."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

from check_fast_mixed import generation
from check_mixed_native import NATIVE, WORKER
from check_pack_sites import GRANTS, audit, controls, identity, quality_rows, read, schedule, score
from check_paired_stock import DATA


def missing(tasks, passed, required):
    rows = sorted(required-passed)
    return [(j, i, tasks[j][i]["id"]) for j, i in rows]


def inspect(model, held):
    path = Path("holdout") if held else Path()
    record = read(NATIVE/path, "nvfp4-quality-final")
    if record["files"] != identity(model)["files"]:
        raise ValueError("different NVFP4 model")
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    panel = schedule(model, True, holdout=held)
    tasks = quality_rows(model, holdout=held)

    def passed(pairs):
        grades, _ = score(tok, *tasks, pairs)
        return {(j, i) for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}

    _, pairs = audit("nvfp4", "quality-final", panel, candidate=NATIVE/path,
                     worker=WORKER, resident=GRANTS["nvfp4"])
    native = passed(pairs)
    required = set()
    print("NVFP4", "independent" if held else "original", len(native))
    for name, _, reference in controls(panel, held):
        ref = passed(reference)
        required.update(ref)
        print(name, "correct", len(ref), "lost", len(ref-native), "gained", len(native-ref))
    lost = missing(tasks, native, required)
    print("union", len(required), "lost requests", len(lost), "distinct tasks",
          len({r[2] for r in lost}), "role, pair, id", lost)
    return not lost


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bf16", type=Path)
    parser.add_argument("nvfp4", type=Path)
    args = parser.parse_args()
    if read(DATA/"native", "bf16-quality-final")["files"] != identity(args.bf16)["files"]:
        raise ValueError("different BF16 model")
    results = [generation(args.bf16, True, held, folder=DATA/"native", worker=WORKER)
               for held in (False, True)]
    results.extend(inspect(args.nvfp4, held) for held in (False, True))
    if not all(results):
        raise SystemExit("Quality retention remains open")
