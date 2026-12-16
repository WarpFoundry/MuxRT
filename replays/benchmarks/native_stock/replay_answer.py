"""Reproduce one scored answer at several widths on MuxRT or SGLang."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from client_burst import service, streamed
from staggered_panel import identity, sequence_groups


def replay(binary, model, profile, budget, seed, task, prefix):
    groups, tasks = sequence_groups(model, profile, seed)
    index, = [i for i, row in enumerate(tasks) if row["id"] == task]
    group = groups[index // 4]
    position = index % 4
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    report = dict(identity(model), task=task, seed=seed, expected=tasks[index]["answer"],
                  engine="muxrt" if binary else "sglang", trials=[])
    if binary:
        report["binary"] = sha256(binary.read_bytes()).hexdigest()
    with TemporaryDirectory() as tmp:
        os.environ["MUXRT_CACHE"] = str(Path(tmp) / "cache")
        with service(model, binary, Path(tmp), report, budget=budget) as proc:
            key = 0
            for width in (4, 2, 1):
                start = position // width * width
                batch = group[start:start+width]
                for repeat in range(2):
                    rows = streamed(proc, model, batch, key)
                    key += width
                    tokens = rows[position-start]["tokens"]
                    if len(tokens) != batch[position-start][1]:
                        raise ValueError("incomplete output")
                    text = tokenizer.decode(tokens, skip_special_tokens=False)
                    answer = text.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip().replace(", ", ",")
                    report["trials"].append(dict(width=width, repeat=repeat, tokens=tokens, answer=answer))
            if prefix:
                prompt = group[position][0]
                # Replay the observed prefix as input to vary the point at
                # which execution switches from prefill to incremental steps.
                observed = report["trials"][0]["tokens"]
                if not 0 < prefix < len(observed):
                    raise ValueError("prefix must leave one prediction")
                report["prefix_probes"] = []
                for length in range(prefix+1):
                    ids = prompt + observed[:length]
                    output, = streamed(proc, model, [(ids, prefix+1-length)], key)
                    key += 1
                    combined = observed[:length] + output["tokens"]
                    if len(combined) != prefix+1:
                        raise ValueError("incomplete prefix probe")
                    report["prefix_probes"].append(dict(length=length, tokens=combined))
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    engine = parser.add_mutually_exclusive_group(required=True)
    engine.add_argument("--binary", type=Path)
    engine.add_argument("--sglang", action="store_const", const=None, dest="binary")
    for name in ("model", "profile"):
        parser.add_argument(name, type=Path)
    parser.add_argument("budget", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("task")
    parser.add_argument("--prefix", type=int, default=0)
    print(json.dumps(replay(**vars(parser.parse_args()))))
