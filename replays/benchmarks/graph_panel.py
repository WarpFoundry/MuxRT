"""Retokenize the frozen multiple-choice questions as plain completions."""
import argparse
import gzip
import json
from pathlib import Path

from .graph_quality import CAPACITY, LABELS, digest, questions


def completion(text):
    start = "<|im_start|>user\n"
    end = "\nReply with the letter only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe correct answer is ("
    if not text.startswith(start) or not text.endswith(end) or text.count("<|im_end|>") != 1:
        raise ValueError("unrecognized frozen question template")
    return text[len(start):-len(end)] + "\nThe correct answer is ("


def convert(panel, original, target, output):
    from tokenizers import Tokenizer

    prompts = questions(panel, original)
    with gzip.open(LABELS) as f:
        base = json.load(f)
    src, dst = [Tokenizer.from_file(str(p/"tokenizer.json")) for p in (original, target)]
    def encode(text):
        ids = dst.encode(text, add_special_tokens=False).ids
        if not 0 < len(ids) < CAPACITY or dst.decode(ids, skip_special_tokens=False) != text:
            raise ValueError("lossy encoding or question exceeds the context limit")
        return ids

    letters = {}
    for letter in base["letters"]:
        token, = encode(letter)
        letters[letter] = token
    if len(set(letters.values())) != len(letters):
        raise ValueError("answer letters must have distinct IDs")
    rows = []
    for row, ids in zip(base["rows"], prompts, strict=True):
        text = src.decode(ids, skip_special_tokens=False)
        if src.encode(text, add_special_tokens=False).ids != ids:
            raise ValueError("lossy source question")
        rows.append(dict(row, tokens=encode(completion(text))))
    labels = dict(data=base["data"], rows=base["rows"], letters=letters,
                  tokenizer=digest(target/"tokenizer.json"), original=base["prefix"],
                  template="plain-completion-v1")
    output.mkdir()
    path = output/"panel.json"
    path.write_bytes(json.dumps(dict(labels, rows=rows), sort_keys=True).encode())
    labels["prefix"] = digest(path)
    (output/"labels.json.gz").write_bytes(gzip.compress(json.dumps(labels, sort_keys=True).encode(), mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("panel", "original", "target", "output"):
        parser.add_argument(key, type=Path)
    convert(**vars(parser.parse_args()))
