"""Serialize an omitted tied BF16 output head for matched service comparisons."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path
import shutil

from safetensors import safe_open


def materialize(source, dest):
    config = json.loads((source / "config.json").read_text())
    if config.get("tie_word_embeddings") is not True:
        raise ValueError("expected tied input and output weights")
    weights = source / "model.safetensors"
    if list(source.glob("*.safetensors")) != [weights] or list(source.glob("*.index.json")):
        raise ValueError("expected one unsharded checkpoint")
    embedding, head = "model.embed_tokens.weight", "lm_head.weight"
    shape = [config["vocab_size"], config["hidden_size"]]
    with safe_open(weights, framework="numpy") as tensors:
        if head in tensors.keys():
            raise ValueError("checkpoint already has an explicit head")
        view = tensors.get_slice(embedding)
        if view.get_dtype() != "BF16" or view.get_shape() != shape:
            raise ValueError("unexpected embedding dtype or dimensions")

    # Keep every original data byte and offset. Append the embedding's exact
    # byte range, without decoding floating point or changing the tied flag.
    with weights.open("rb") as src:
        header = json.loads(src.read(int.from_bytes(src.read(8), "little")))
        origin = src.tell()
        size = weights.stat().st_size - origin
        start, end = header[embedding]["data_offsets"]
        header[head] = dict(header[embedding], data_offsets=[size, size + end - start])
        raw = json.dumps(header, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        dest.mkdir()
        output = dest / weights.name
        with output.open("xb") as dst:
            dst.write(len(raw).to_bytes(8, "little"))
            dst.write(raw)
            shutil.copyfileobj(src, dst, 8 << 20)
            src.seek(origin + start)
            remaining = end - start
            while remaining:
                block = src.read(min(8 << 20, remaining))
                if not block:
                    raise EOFError("truncated embedding")
                dst.write(block)
                remaining -= len(block)

    for path in source.iterdir():
        if path.is_file() and path.suffix in (".json", ".txt", ".jinja", ".model"):
            shutil.copyfile(path, dest / path.name)
    with safe_open(output, framework="numpy") as tensors:
        if tensors.get_slice(head).get_shape() != shape:
            raise ValueError("invalid serialized head")
    with output.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    print(materialize(args.source, args.dest))
