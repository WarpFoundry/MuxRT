"""Audit gold-prefix scores separately from greedy exact answer retention."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import accumulate
from math import exp, fsum, isfinite
from pathlib import Path

from answer_likelihood import identity, prompts, queries, schedule_digest
from check_full_post import RESULT as BF16
from check_short_fp4 import ROOT, RESULT as NVFP4, read

FOLDER = ROOT/"likelihood"
WORKER = "3844168c2c98659be8cff0f2f837a4eb4293e82f5bc52189b5a379c06cbde920"


def validate(mode, panel, native, stock, cap=0, *, worker=WORKER, replay=False, profile=None):
    before = read(ROOT, mode+"-native")
    if profile is not None:
        before["plugin"], before["layout"] = profile
    control = read(ROOT, mode+"-vllm")
    for run in (native, stock):
        if (any(run[k] != before[k] for k in ("files", "gpu"))
                or run["schedule"] != schedule_digest(panel)):
            raise ValueError("different model, GPU or answer prefixes")
        for (_, token), (winner, target, loss, best) in zip(queries(panel), run["rows"], strict=True):
            if (token != target or type(winner) is not int or not 0 <= winner < 151936
                    or not isfinite(loss) or not isfinite(best) or not 0 <= best <= loss
                    or (winner == target and best != loss)):
                raise ValueError("invalid target probability")
    if native["worker"] != worker or any(native[k] != before[k] for k in ("plugin", "bf16_reduction", "layout")):
        raise ValueError("different native score probe")
    if native.get("cap", 0) != cap or stock["cap"] != (cap or control["cap"]):
        raise ValueError("different budget")
    if cap:
        for (ids, _), trace in zip(queries(panel), native.get("cached", []), strict=True):
            count = (len(ids)+cap-1)//cap
            size, extra = divmod(len(ids), count)
            if trace != list(accumulate(size+int(i < extra) for i in range(count))):
                raise ValueError("unexpected native chunk trace")
    lengths = [len(answer) for *_, answer in panel] if replay else 1
    if (stock.get("trace", False) is not replay or any(stock[k] != control[k] for k in ("chunked", "version"))
            or stock["runtime"] != dict(control["runtime"], max_tokens=lengths)):
        raise ValueError("different external scoring policy")


def metrics(rows):
    n = len(rows)
    loss = fsum(r[2] for r in rows)/n
    return dict(tokens=n, correct=sum(r[0] == r[1] for r in rows),
                nll=round(loss, 6), perplexity=round(exp(loss), 6))


def parity(a, b):
    maximum = max(abs(x[i]-y[i]) for x, y in zip(a, b, strict=True) for i in (2, 3))
    if maximum > 1e-5 or any(x[:2] != y[:2] for x, y in zip(a, b, strict=True)):
        raise ValueError("different top token or log probability")
    return maximum


def report(mode, panel, native, stock):
    validate(mode, panel, native, stock)
    folder = BF16 if mode == "bf16" else NVFP4
    indices, groups = defaultdict(int), defaultdict(list)
    existing = {held: read(folder/("holdout" if held else ""), mode+"-quality-final")["trials"]
                for held in (False, True)}
    offset = 0
    drift = []
    seen = set()
    for held, column, key, ids, answer in panel:
        duplicate = tuple(ids) in seen
        seen.add(tuple(ids))
        i = indices[held, column]
        indices[held, column] += 1
        winner = existing[held][i][int(column == "lookup")]["tokens"][0]
        if winner != native["rows"][offset][0]:
            drift.append((held, key))
        group = ("independent" if held else "original", column)
        for j in range(len(answer)):
            index = offset+j
            groups[group].append(index)
            groups["all"].append(index)
            if not duplicate:
                groups["unique"].append(index)
            if not j:
                groups["first"].append(index)
        offset += len(answer)
    if len(seen) != 112 or offset != 1659:
        raise ValueError("unexpected panel size")
    print(mode, "standalone vs mixed first-token differences", drift)
    for group, indices in groups.items():
        a, b = ([r["rows"][i] for i in indices] for r in (native, stock))
        print(group, "MuxRT", metrics(a), "vLLM", metrics(b),
              "different winners", sum(x[0] != y[0] for x, y in zip(a, b, strict=True)))
    if drift:
        raise ValueError("different mixed first tokens")
    print("maximum absolute log probability difference", parity(native["rows"], stock["rows"]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bf16", "nvfp4"))
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    native, stock = (read(FOLDER, args.mode+"-"+arm) for arm in ("native", "stock"))
    if identity(args.model)["files"] != native["files"]:
        raise ValueError("different supplied weights")
    report(args.mode, list(prompts(args.model)), native, stock)
