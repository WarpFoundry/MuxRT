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
from rms_tree_profile import specs
from staggered_panel import quality_rows

DATA = BASE/"rms-trees"
WORKERS = {
    "8-16": CURRENT,
    "fma-16-8": "676f8590f98f6f072745574f3a0e14957a1c7a0c626c8bfade6b9a2c6b08bb6c",
    "fma-16-16": "34ad03ae4ec282fb9b77f5c102ca3af050f70476032af756917f254fbf4c65ab",
    "fma-8-8": "be1fd63d7d82ffc9b24dc4b6f6fda56da8e2332b0ceed410a6d44f3dc04e8084",
    "16-8": "53329f4df80bcddb3f38e3b95bb698ade7327dcc92eae6cc1ab448a690eb8eea",
    "16-16": "4f98f03e2f921e05a9e0ba9944688c001a2f8707b63b27a473d6e9eb48395fd8",
    "8-8": "03c3f314d2cae210cfb8a2ad2bf5b5292a6d2122513fa5bd647504d64576e281",
}


def check_arithmetic():
    kernels = json.loads((DATA/"arithmetic.json").read_text())
    expected = specs()
    if kernels.keys() != expected.keys():
        raise ValueError("different compiled kernels")
    mul, fma = "mul.f32x2", "fma.rn.f32x2"
    prefixes = {("0", 16): [mul, mul, fma, fma], ("1", 16): [mul]*4,
                ("0", 8): [mul, fma, fma]*2, ("1", 8): [mul]*2+[fma]*4}
    for key, (name, width) in expected.items():
        record = kernels[key]
        if (record["name"] != name or record["warps"] != width
                or record["arithmetic"] != prefixes[name[-1], width]
                or len(bytes.fromhex(record["ptx_sha256"])) != 32):
            raise ValueError("unexpected compiled reduction")


def controls(panel, independent):
    for arm, folder in (("original", BASE), ("fresh", CACHE)):
        for cap, name in ((0, "quality-vllm-0"), (128, "quality-vllm"), (320, "quality-vllm-320")):
            _, widths = fingerprint(folder, arm, cap, name)
            if independent:
                verify_profile(HELD, arm, cap, name)
            _, pairs = audit("nvfp4", name, panel, controls=HELD/arm if independent else folder)
            yield f"{arm}-{cap}", "-".join(map(str, widths)), pairs


def native(panel, independent, key, cap=0):
    path = STABLE if key == "8-16" else DATA/key
    if cap:
        path = DATA/f"cap{cap}"/key
    if independent:
        path = path/"holdout"
    return audit("nvfp4", "quality-final", panel, candidate=path, worker=WORKERS[key], request_cap=cap)[1]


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

    def evaluate(pairs):
        return score(tokenizer, *tasks, pairs)

    refs = list(controls(panel, independent))
    required = set()
    reference_scores = {name: evaluate(pairs) for name, _, pairs in refs}
    for correct, _ in reference_scores.values():
        required.update((j, i) for j, col in enumerate(correct) for i, ok in enumerate(col) if ok)
    runs = {key: native(panel, independent, key) for key in WORKERS}
    for key in ("8-16", "16-8"):
        shorter = native(panel, independent, key, 128)
        if first(shorter) != first(runs[key]):
            raise ValueError(f"cap changed first tokens for {key}")
    report = {}
    for key, pairs in runs.items():
        ok, text = evaluate(pairs)
        report[key] = dict(scores=list(map(sum, ok)),
                           missed=[tasks[j][i]["id"] for j, i in sorted(required) if not ok[j][i]],
                           first_differences={name:different(first(pairs), first(other)) for name, _, other in refs})
        for name, widths, _ in refs:
            if key == (widths if widths == "8-16" else "fma-"+widths):
                other, answers = reference_scores[name]
                report[key].setdefault("same_warp_counts", {})[name] = dict(
                    different_answers=list(map(different, text, answers)),
                    different_grades=list(map(different, ok, other)))
        if key.startswith("fma-"):
            report[key]["changed_by_fma"] = different(first(pairs), first(runs[key[4:]]))
    matched = report["fma-16-8"]
    if (matched["first_differences"]["fresh-128"]
            or any(matched["same_warp_counts"]["fresh-128"]["different_grades"])):
        raise ValueError("16/8 did not reproduce the fresh 128 first tokens and grades")
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--require-parity", choices=WORKERS)
    args = parser.parse_args()
    check_arithmetic()
    failures = []
    for independent in (False, True):
        print("independent" if independent else "original")
        report = check(args.model, independent)
        print(json.dumps(report, indent=2))
        if args.require_parity:
            failures.extend(report[args.require_parity]["missed"])
    if failures:
        raise SystemExit(f"missing control items: {failures}")
