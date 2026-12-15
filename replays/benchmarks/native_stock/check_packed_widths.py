"""Measure fused NVFP4 arithmetic against unchanged controls and a projection diagnostic."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

from tokenizers import Tokenizer
from check_answer_likelihood import FOLDER, identity, metrics, parity, prompts, read, validate
from check_likelihood_caps import CACHE, compare, reference, verified
from check_rms_trees import controls, different, first
from check_short_fp4 import GRANTS, RESULT, audit, quality_rows, schedule, score
from width_projection import verify

ROOT = FOLDER/"widths"
PROBES = {8: "4df420cde0289a17297d2f93a8fda5bfd29c4d44dde9143eca06191f44c1b534",
          16: "21d2379a063ef92e7340449d1861feab6063a2873f955e5c401a5ad2b4ff2084"}
WORKERS = {8: "77f3ab627fa00217837da5f07b8560d32a4ceaf09b4525b4774376e6d1bb5775",
           16: "819476fc48595493c1f3f131b643c39b9971a2626b19a0086b33f83325b0c77d"}


def likelihood(model, width, cap, private=False):
    native = read(ROOT, f"score-{width}")
    if identity(model)["files"] != native["files"]:
        raise ValueError("wrong checkpoint")
    if private:
        receipt = read(ROOT, "projection")
        verify(receipt["original"], receipt["changed"])
        raw = gzip.decompress((ROOT/"private.json.gz").read_bytes())
        stock = verified(raw, receipt["profile"], json.loads((CACHE/"fresh-320.json").read_text()))
    else:
        stock = reference("fresh", cap)
    panel = list(prompts(model))
    validate("nvfp4", panel, native, stock, cap, worker=PROBES[width])
    a, b = native["rows"], stock["rows"]
    errors = [max(abs(x[i]-y[i]) for i in (2, 3)) for x, y in zip(a, b, strict=True)]
    print(width, "private" if private else "stock", metrics(a), metrics(b), compare(a, b),
          "max delta", max(errors), "over tolerance", sum(v > 1e-5 for v in errors))
    if width == 8 or private:
        parity(a, b)


def mixed(model, held):
    path = Path("holdout") if held else Path()
    tasks = quality_rows(model, holdout=held)
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    panel = schedule(model, True, holdout=held)
    refs = {key: pairs for key, _, pairs in controls(panel, held)}
    base = read(RESULT/path, "nvfp4-quality-final")

    def successes(pairs):
        grades = score(tok, *tasks, pairs)[0]
        return {(j, i) for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}

    def names(indices):
        return sorted({tasks[j][i]["id"] for j, i in indices})

    required = set().union(*(successes(pairs) for pairs in refs.values()))
    deployed = successes([[r["tokens"] for r in pair] for pair in base["trials"]])
    for width, cap in ((8, 128), (16, 320)):
        folder = ROOT/f"w{width}"/path
        run = read(folder, "nvfp4-quality-final")
        if any(run[k] != base[k] for k in ("plugin", "bf16_reduction")):
            raise ValueError("different precision setup")
        _, pairs = audit("nvfp4", "quality-final", panel, candidate=folder, worker=WORKERS[width],
                         request_cap=cap, resident=GRANTS["nvfp4"])
        target = refs[f"fresh-{cap}"]
        correct = successes(pairs)
        print(held, width, "correct", len(correct), "first changes", different(first(pairs), first(target)),
              "grade changes", len(correct ^ successes(target)), "all-control misses", names(required-correct),
              "lost", names(deployed-correct), "gained", names(correct-deployed))
        if width == 8 and (correct != successes(target) or first(pairs) != first(target)):
            raise ValueError("16/8 replay changed first tokens or grades")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    likelihood(args.model, 8, 128)
    likelihood(args.model, 16, 320)
    for held in (False, True):
        mixed(args.model, held)
    likelihood(args.model, 16, 320, private=True)
