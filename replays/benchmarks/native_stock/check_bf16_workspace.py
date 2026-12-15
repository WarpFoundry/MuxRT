"""Verify BF16 budget stability without a cuBLAS workspace allowance."""
from argparse import ArgumentParser
from pathlib import Path

from check_down_reduction import BINARY, ROOT, SPAN, audit, receipt, schedule, validate
from check_staggered import score
from staggered_panel import quality_rows
from tokenizers import Tokenizer

ZERO = "8c04fa0164927f241cf0ff02e7b14fd1415c8a2f9fdf58d65d6207f6c8f7ad38"


def compare(model):
    base, inconsistent = validate(model, receipt("bf16", BINARY, "bf16"))
    trial, remaining = validate(model, receipt("zero", ZERO, "bf16"))
    changed = [(key, limit) for key in base for limit in base[key] if base[key][limit] != trial[key][limit]]
    if inconsistent != ["lookup/10"] or remaining or changed != [("lookup/10", 320)]:
        raise ValueError("unexpected budget sensitivity")
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    tasks = quality_rows(model, holdout=True)
    item = tasks[1][10]
    for label, answers in (("production", base), ("zero", trial)):
        outputs = [tok.decode(t, skip_special_tokens=True) for t in answers[item["id"]].values()]
        if item["answer"] in outputs:
            raise ValueError("unexpected grade")
        print(label, outputs, "target", item["answer"])

    panel = schedule(model, False)
    control, reference = audit("bf16", "vllm-0", panel)
    print("vLLM", control)
    grades = []
    for folder, worker in ((SPAN, BINARY), (ROOT/"zero", ZERO)):
        timing, tokens = audit("bf16", "timing-final", panel, candidate=folder, worker=worker, bf16_cap=256)
        if tokens != reference:
            raise ValueError("timing output changed")
        _, pairs = audit("bf16", "quality-final", schedule(model, True),
                         candidate=folder, worker=worker, bf16_cap=256)
        correct, _ = score(tok, *quality_rows(model), pairs)
        grades.append(correct)
        print(folder.name, timing, list(map(sum, correct)))
    if grades[0] != grades[1]:
        raise ValueError("item grades changed")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    compare(parser.parse_args().model)
