"""Recheck paired BF16 reductions in mixed dispatches against unchanged controls."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

from check_auto_reduction import RESULT, GRANTS, audit, read, schedule
from check_full_post import DATA, FOLDER, ROOT, quality_rows, score
from check_pack_sites import divergence
from check_peer_fast import DUAL, FAST, evaluate, reference

MIXED = FAST/"mixed"


def generation(model, quality, held=False, *, folder=MIXED, worker=DUAL["cached"]):
    path = Path("holdout") if held else Path()
    name = "quality-final" if quality else "timing-final"
    run = read(folder/path, "bf16-"+name)
    previous = read(RESULT/path, "bf16-"+name)
    if (run["version"] != "MuxRT math-preview" or
            any(run[k] != v for k, v in previous.items() if k not in ("worker", "version", "trials"))):
        raise ValueError("changed deployment")
    panel = schedule(model, quality, holdout=held)
    perf, actual = audit("bf16", name, panel, candidate=folder/path, worker=worker,
                         bf16_cap=256, resident=GRANTS["bf16"])
    control, expected = audit("bf16", "quality-vllm-0" if quality else "vllm-0", panel,
                              controls=DATA/path if held else FOLDER, full_reduction=True)
    if not quality:
        print("mixed rates", perf, control, "identical timing tokens", actual == expected)
        return actual == expected and all(perf[k] > control[k] for k in ("incoming_tokens_per_s", "ongoing_tokens_per_s"))

    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    stops = {tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
    tasks = quality_rows(model, holdout=held)
    historical = read(ROOT/path, "bf16-quality-final")

    def tokens(record):
        return [[r["tokens"] for r in trial] for trial in record["trials"]]

    def solved(rows):
        results = score(tokenizer, *tasks, rows)[0]
        return {(j, i) for j, col in enumerate(results) for i, ok in enumerate(col) if ok}

    correct = solved(actual)
    print("independent" if held else "original", "correct", len(correct))
    retain = True
    for key, ref in [("vLLM", expected), ("release", tokens(previous)), ("historical", tokens(historical))]:
        changes = [divergence(a, b, stops) for t, u in zip(actual, ref, strict=True)
                   for a, b in zip(t, u, strict=True)]
        lost = sorted(tasks[j][i]["id"] for j, i in solved(ref)-correct)
        print(key, "correct", len(solved(ref)), "lost", lost, "identical", changes.count(None),
              "after stop only", changes.count("after_stop"))
        retain &= not lost
    return retain


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    serial, expected = reference("bf16", args.model)
    changed, _ = evaluate("bf16", serial, expected, "cached", DUAL["cached"], True, MIXED)
    checks = [generation(args.model, True, held) for held in (False, True)]
    checks.append(generation(args.model, False))
    if changed or not all(checks):
        raise SystemExit("Mixed BF16 did not pass all checks")
