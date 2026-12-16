"""Fixed technical prose and markup continuations for gold-prefix replay."""
from pathlib import Path
import subprocess

from tokenizers import Tokenizer

REVISION = "9fdd6b83a88d01d4f6116fe726c0f9676dfeb766"
DOCUMENTS = ("requirements", "development-plan", "first-chat", "interfaces",
             "model-packages", "multi-model-execution")
PREFIXES = (64, 256, 512, 768)
CONTINUATION = 128


def windows(ids):
    # Disjoint quarters keep prompt and target tokens local to each passage.
    for i, length in enumerate(PREFIXES):
        start = i * len(ids) // len(PREFIXES)
        end = (i + 1) * len(ids) // len(PREFIXES)
        if end - start < length + CONTINUATION:
            raise ValueError("document too short for disjoint passages")
        yield ids[start:start+length], ids[start+length:start+length+CONTINUATION]


def passages(model):
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    # Some exported tokenizers truncate whole documents before slicing.
    tokenizer.no_truncation()
    tokenizer.no_padding()
    for name in DOCUMENTS:
        text = subprocess.check_output(["git", "show", f"{REVISION}:docs/{name}.md"],
                                       cwd=Path(__file__).parent).decode("utf-8")
        tokens = tokenizer.encode(text, add_special_tokens=False).ids
        for prefix, answer in windows(tokens):
            yield REVISION, name, len(prefix), prefix, answer
