"""Audit sparse early down corrections against exact integer rounding and full answers."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import struct

from tokenizers import Tokenizer

from check_down_reduction import BINARY, SPAN, audit, controls, quality_rows, read, schedule, score
from check_down_tiles import TILED
from check_down_reduction import PROBE, receipt
from staggered_panel import schedule_digest

WORKER = "4cecd6a8d69b2869fadf77fa63f887878f32584ac70a38564b5b73a951205857"


def alphas(model):
    def f32(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    with (model/"model.safetensors").open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
        for layer in range(5):
            factors = []
            for key in ("input", "weight"):
                info = header[f"model.layers.{layer}.mlp.down_proj.{key}_global_scale"]
                begin, end = info["data_offsets"]
                if info["dtype"] != "F32" or end-begin != 4:
                    raise ValueError("expected one FP32 scale")
                f.seek(8+length+begin)
                factors.append(f32(1/struct.unpack("<f", f.read(4))[0]))
            yield struct.unpack("<I", struct.pack("<f", factors[0]*factors[1]))[0]


def rounded(dot, alpha):
    # dot is scaled by 2**20. Retain all integer bits through the
    # 24-bit alpha significand multiply, then round once to BF16.
    if not dot:
        return 0
    magnitude = abs(dot)*((1 << 23) | (alpha & 0x7fffff))
    shift = magnitude.bit_length()-8
    high, low = divmod(magnitude, 1 << shift)
    half = 1 << (shift-1)
    high += int(low > half or low == half and high & 1)
    exponent = (alpha >> 23)-23-20+shift+7
    if not 0 < exponent < 254:
        raise ValueError("reference outside normal BF16 range")
    return (int(dot < 0) << 15) | ((exponent-1)*128+high)


def cross_check(model, run):
    # Different packed-input observers independently decode the same
    # eight 751-token prompts. The competing algorithms differ, so only
    # intersect their sparse coordinates on the unchanged trajectory.
    previous = receipt("observer", PROBE)
    direct = read(TILED/"flow/recheck", "direct")
    if (direct["reference_rounding"] != "fp64-to-bf16"
            or any(direct[k] != previous[k] for k in previous if k != "trials")):
        raise ValueError("different live comparison")
    items = quality_rows(model, holdout=True)[1]
    positions = {item["id"]: 2*i+1 for i, item in enumerate(items)}
    total = Counter()
    for old, new in zip(previous["trials"], direct["trials"], strict=True):
        if any(old[k] != new[k] for k in old if k != "edits"):
            raise ValueError("a projection or generated response changed")
        sites = run["holdout"]["rows"][positions[new["item"]]][0]["sites"]
        for site, (before, after) in enumerate(zip(old["edits"], new["edits"], strict=True)):
            for a, b in zip(before, after, strict=True):
                if a[:3] != b[:3]:
                    raise ValueError("different projection operands or results")
                if not new["patch"]:
                    total["changed"] += int(a[3] != b[3])
                    total["native" if b[1] == b[3] else "trial" if b[2] == b[3] else "neither"] += 1
            if new["patch"] or site % 4 != 3 or site//4 >= 5:
                continue
            alpha, entries = sites[site//4]
            words = {i: (base, ref) for i, base, _, ref in after}
            for i, dot, base, _, _ in entries:
                if i in words:
                    total["overlap"] += 1
                    if words[i] != (base, rounded(dot, alpha)):
                        raise ValueError("integer and separately decoded FP64 results differ")
    print("independent live comparison", total)
    if total != dict(changed=12, native=529, trial=1029, neither=9, overlap=979):
        raise ValueError("unexpected cross-check coverage")


def verify(model, run):
    ref = read(SPAN, "nvfp4-timing-final")
    if run["worker"] != WORKER or any(run[k] != ref[k] for k in ("files", "gpu")):
        raise ValueError("different worker, GPU or weights")
    scales = list(alphas(model))
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    stops = {tok.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
    counts = [[Counter() for _ in scales] for _ in range(2)]
    failed = False
    for held in (False, True):
        name = "holdout" if held else "original"
        group = run[name]
        panel = schedule(model, True, holdout=held)
        tasks = quality_rows(model, holdout=held)
        if group["panel"] != schedule_digest(panel) or len(group["rows"]) != 2*len(panel):
            raise ValueError("wrong panel")
        folder = SPAN/"holdout" if held else SPAN
        _, base = audit("nvfp4", "quality-final", panel, candidate=folder, worker=BINARY, bf16_cap=256)
        trial = []
        for k, arms in enumerate(group["rows"]):
            i, j = divmod(k, 2)
            tokens = base[i][j]
            stop = next((idx+1 for idx, t in enumerate(tokens) if t in stops), len(tokens))
            if len(arms) != 2 or arms[0]["tokens"] != tokens[:stop]:
                raise ValueError("control drift")
            if not j:
                trial.append([])
            trial[i].append(arms[1]["tokens"])
            for arm, row in enumerate(arms):
                out = row["tokens"]
                if (not 1 <= len(out) <= 64 or any(t in stops for t in out[:-1])
                        or len(out) < 64 and out[-1] not in stops):
                    raise ValueError("incomplete generation")
                for layer, (site, scale) in enumerate(zip(row["sites"], scales, strict=True)):
                    alpha, records = site
                    if alpha != scale or layer == 0 and site != arms[0]["sites"][0]:
                        raise ValueError("wrong scale or different initial input")
                    last = -1
                    for index, dot, native, tiled, corrected in records:
                        if (not last < index < len(panel[i][j][0])*2560 or native == tiled
                                or abs(dot) > 9728*12**2*229376**2):
                            raise ValueError("invalid sparse comparison")
                        last = index
                        exact = rounded(dot, alpha)
                        counts[arm][layer].update(dict(total=1, native=int(native == exact),
                                                       tiled=int(tiled == exact), corrected=int(corrected == exact)))

        def successes(pairs):
            grades = score(tok, *tasks, pairs)[0]
            return {(j, i) for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}

        def ids(items):
            return [tasks[j][i]["id"] for j, i in sorted(items)]

        before, after = successes(base), successes(trial)
        required = set().union(*(successes(p) for _, _, p in controls(panel, held)))
        print(name, [sum(j == col for j, i in after) for col in (0, 1)],
              "gained", ids(after-before), "lost", ids(before-after), "missed", ids(required-after))
        failed |= bool((before | required)-after)
    for arm, layers in enumerate(counts):
        for layer, tally in enumerate(layers):
            print(arm, layer, tally)
        print("total", arm, sum(layers, Counter()))
        if not all(c["total"] and c["corrected"] == c["total"] for c in layers):
            raise ValueError("missing or inaccurate compensated outputs")
    cross_check(model, run)
    return failed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    if verify(args.model, read(TILED/"flow/recheck", "run")):
        raise SystemExit("sparse correction failed answer retention")
