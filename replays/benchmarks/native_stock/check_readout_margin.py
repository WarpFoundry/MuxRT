"""Locate missing control answers relative to the final BF16 rounding."""
from argparse import ArgumentParser
from pathlib import Path
import struct

from tokenizers import Tokenizer

from check_decode_width import CURRENT, PREVIOUS, STABLE
from check_rms_holdout import DATA
from check_staggered import audit, read, schedule, schedule_digest, score
from staggered_panel import quality_rows

PROBE = "14a9a1b50bed6f9885243fe83393c3718d6b072778c52e467bd15311702938e5"


def bf16(x):
    word, = struct.unpack("<I", struct.pack("<f", x))
    bits = (word + 0x7fff + ((word >> 16) & 1)) & 0xffff0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def check(model):
    probe = read(STABLE, "margins")
    ref = read(STABLE, "nvfp4-quality-final")
    if probe["worker"] != PROBE or any(probe[k] != ref[k] for k in ("gpu", "files")):
        raise ValueError("probe identity changed")
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    for name in ("original", "holdout"):
        independent = name == "holdout"
        panel = schedule(model, True, holdout=independent)
        tasks = quality_rows(model, holdout=independent)
        if probe[name]["panel"] != schedule_digest(panel):
            raise ValueError("different input panel")
        folder = STABLE/"holdout" if independent else STABLE
        _, pairs = audit("nvfp4", "quality-final", panel, candidate=folder, worker=CURRENT)
        passed, _ = score(tokenizer, *tasks, pairs)
        base = PREVIOUS.parent.parent
        sources = (DATA/"original", DATA/"fresh") if independent else (base, base/"nvfp4-reductions")
        refs = [audit("nvfp4", "quality-vllm"+suffix, panel, controls=source)[1]
                for source in sources for suffix in ("-0", "", "-320")]
        correct = [score(tokenizer, *tasks, r)[0] for r in refs]
        tied = changed = 0
        for index, row in zip(range(2*len(panel)), probe[name]["rows"], strict=True):
            i, j = divmod(index, 2)
            winner, best = row["winner"], row["best"]
            if pairs[i][j][0] != winner:
                raise ValueError(f"standalone first token differs at {name} {i}/{j}")
            targets = [r[i][j][0] for r in refs]
            values = {token: (x, rounded, rank) for token, x, rounded, rank in row["scores"]}
            if set(values) != {winner, best, *targets} or values[best][2] != 1:
                raise ValueError("missing reference scores")
            for token, (x, rounded, rank) in values.items():
                if (bf16(x) != rounded or x > values[best][0] or rank < 1
                        or (rounded, -token) > (values[winner][1], -winner)):
                    raise ValueError("invalid greedy selection")
            tied += row["ties"] > 1
            changed += best != winner
            if not passed[j][i]:
                for target in sorted({t for t, c in zip(targets, correct) if c[j][i]}):
                    x, _, rank = values[target]
                    print(name, tasks[j][i]["id"], "rank", rank, "gap", values[best][0]-x)
        print(name, "ties", tied, "changed by rounding", changed)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    check(parser.parse_args().model)
