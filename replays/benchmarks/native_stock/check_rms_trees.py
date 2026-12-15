"""Compare independent RMS reduction choices to frozen NVFP4 controls."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from tokenizers import Tokenizer

from check_decode_width import CURRENT, STABLE
from check_nvfp4_reductions import BASE, CACHE, fingerprint
from check_rms_holdout import DATA as HELD, ANSWERS, inputs, verify_profile
from check_staggered import audit, schedule, score
from staggered_panel import quality_rows

DATA = BASE/"rms-trees"
WORKERS = {
    "8-16": CURRENT,
    "16-8": "53329f4df80bcddb3f38e3b95bb698ade7327dcc92eae6cc1ab448a690eb8eea",
    "16-16": "4f98f03e2f921e05a9e0ba9944688c001a2f8707b63b27a473d6e9eb48395fd8",
    "8-8": "03c3f314d2cae210cfb8a2ad2bf5b5292a6d2122513fa5bd647504d64576e281",
}


def controls(panel, independent):
    for arm, folder in (("original", BASE), ("fresh", CACHE)):
        for cap, name in ((0, "quality-vllm-0"), (128, "quality-vllm"), (320, "quality-vllm-320")):
            _, widths = fingerprint(folder, arm, cap, name)
            if independent:
                verify_profile(HELD, arm, cap, name)
            _, pairs = audit("nvfp4", name, panel, controls=HELD/arm if independent else folder)
            yield f"{arm}-{cap}", "-".join(map(str, widths)), pairs


def native(panel, independent, key):
    path = STABLE if key == "8-16" else DATA/key
    if independent:
        path = path/"holdout"
    return audit("nvfp4", "quality-final", panel, candidate=path, worker=WORKERS[key])[1]


def first(pairs):
    return [row[0] for pair in pairs for row in pair]


def different(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def check(model, independent):
    panel = inputs(model) if independent else schedule(model, True)
    tasks = quality_rows(model, holdout=independent)
    if independent:
        key = [[(r["id"], r["answer"]) for r in column] for column in tasks]
        if sha256(json.dumps(key).encode()).hexdigest() != ANSWERS:
            raise ValueError("independent answers changed")
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    def correct(pairs):
        return score(tokenizer, *tasks, pairs)[0]

    refs = list(controls(panel, independent))
    required = set()
    for _, _, pairs in refs:
        required.update((j, i) for j, col in enumerate(correct(pairs)) for i, ok in enumerate(col) if ok)
    runs = {key: native(panel, independent, key) for key in WORKERS}
    report = {}
    for key, pairs in runs.items():
        ok = correct(pairs)
        report[key] = dict(scores=list(map(sum, ok)),
                           missed=[tasks[j][i]["id"] for j, i in sorted(required) if not ok[j][i]],
                           first_differences={name:different(first(pairs), first(other)) for name, _, other in refs})
    for name, widths, pairs in refs:
        print(name, widths, report[widths]["first_differences"][name])
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    for independent in (False, True):
        print("independent" if independent else "original")
        print(json.dumps(check(args.model, independent), indent=2))
