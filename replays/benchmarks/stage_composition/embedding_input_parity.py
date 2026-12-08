"""Compare the bound row tokenizer with the checkpoint tokenizer on CPU inputs."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import torch
from transformers import AutoTokenizer
from .embedding_row_inputs import bind


def run(checkpoint, body):
    cases = [
        [""], ["", "中", "A longer English sentence.", "🙂", "\t  \n", "café"],
        ["[CLS] literal [SEP]", "[PAD]", "[UNK]", "[MASK]", "简体", "ＡＢＣ", "e\u0301", "a\0b"],
        ["中" * n for n in (0, 1, 30, 253, 254, 350, 510, 511)],
        ["中" * 520], body["texts"], list(reversed(body["texts"])),
    ]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    fields = ("input_ids", "token_type_ids", "attention_mask")

    def original(texts):
        row = tokenizer(texts, padding=True, return_tensors="pt")
        return tuple(row[key] for key in fields)

    parity = {}
    for side in ("left", "right"):
        tokenizer.padding_side = side
        prepare = bind(tokenizer, torch)
        shapes = []
        for texts in cases:
            expected = original(texts)
            tokenizer(["another task"], truncation=True, padding="max_length", max_length=12)
            actual = prepare(texts)
            for a, b in zip(actual, expected, strict=True):
                assert a.device.type == "cpu" and a.dtype == b.dtype and torch.equal(a, b)
            shapes.append(list(actual[0].shape))
        parity[side] = shapes
    samples = []
    for label, encode in (("reference", original), ("provider", prepare),
                          ("provider", prepare), ("reference", original)):
        latencies = []
        for index in range(36):
            before = perf_counter_ns()
            encode(body["texts"])
            if index >= 4:
                latencies.append((perf_counter_ns() - before) / 1000)
        samples.append(dict(arm=label, elapsed_us=latencies))
    return dict(equal_shapes=parity, samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "input", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.checkpoint, json.loads(args.input.read_text())), indent=2) + "\n")
