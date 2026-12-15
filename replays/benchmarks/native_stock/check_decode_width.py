"""Check peer lifetime, decode widths, generation and staggered quality."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

from check_readout import DATA as PREVIOUS, NEW as BASE
from check_staggered import audit, read, schedule, schedule_digest, score
from decode_width import cases
from staggered_panel import quality_rows

EIGHT = PREVIOUS/"split8"
STABLE = PREVIOUS/"stable"
CURRENT = "c15c84d87f1958b0b9c75415c4cf7d7830eb5ff6a57d841d76ce047044817b8e"
WORKERS = {4: "f456c883eb6d18df6d00cc56c3e38f2934cf2542386929f29a96f97204433c7a",
           8: "bf9e08c0ea2bcd6ee25dfa15420d7a31ec0fd884f5b2413c89ba43c5a8fccc10"}


def lifetimes(mode, panel, folder, arm, worker):
    run = read(folder, mode+"-"+arm)
    ref = read(PREVIOUS, mode+"-timing-final")
    if (run["worker"] != worker or any(run[k] != ref[k] for k in ("gpu", "files"))
            or run["schedule"] != schedule_digest(panel)):
        raise ValueError("different model, GPU, worker or prompt set")
    results = []
    for i, (pair, trials) in enumerate(zip(panel, run["trials"], strict=True)):
        peer = i % 2
        outputs = []
        for limit, rows in zip((1, 64), trials, strict=True):
            for j, (row, (prompt, length)) in enumerate(zip(rows, pair, strict=True)):
                expected = limit if j == peer else length
                if row["id"] != str(j) or len(row["tokens"]) != expected or len(row["steps"]) != expected:
                    raise ValueError("invalid response")
                last = -1
                for k, (phase, width, emitted, cached, start) in enumerate(row["steps"]):
                    if (phase != ("decode" if k else "prefill") or width != (2 if k < limit else 1)
                            or emitted != 1 or cached != len(prompt)+k or start <= last
                            or (k < limit and start != rows[peer]["steps"][k][-1])):
                        raise ValueError(f"invalid dispatch {i}/{j}/{k}")
                    last = start
            outputs.append(rows[1-peer]["tokens"])
        if outputs[0][0] != outputs[1][0]:
            raise ValueError("peer lifetime changed prefill")
        results.append(outputs)
    return results


def differences(pairs):
    return [next((i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), None)
            for a, b in pairs]


def quality(mode, model, folder, worker, holdout):
    panel = schedule(model, True, holdout=holdout)
    tasks = quality_rows(model, holdout=holdout)
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))

    def answers(path, binary):
        if holdout:
            path = path/"holdout"
        _, pairs = audit(mode, "quality-final", panel, candidate=path, worker=binary, bf16_cap=256)
        return (*score(tokenizer, *tasks, pairs), pairs)

    old, before, _ = answers(PREVIOUS, BASE)
    new, after, streams = answers(folder, worker)
    print("holdout" if holdout else "original", [sum(x) for x in new])
    for j, items in enumerate(tasks):
        changed = [i for i in range(len(items)) if before[j][i] != after[j][i]]
        lost = [items[i]["id"] for i in changed if old[j][i] and not new[j][i]]
        gained = [items[i]["id"] for i in changed if not old[j][i] and new[j][i]]
        if folder == STABLE and lost:
            raise ValueError(f"previously correct answers lost {lost}")
        if changed:
            print("column", j, "changed", changed, "lost", lost, "gained", gained)

    if folder != STABLE:
        return
    # Separate errors already visible at the prompt boundary from
    # disagreements during continuation. Retain every archived control.
    controls = PREVIOUS.parent.parent
    if holdout:
        from check_rms_holdout import DATA, verify_profile
        sources = (DATA/"original", DATA/"fresh")
    elif mode == "nvfp4":
        sources = (controls, controls/"nvfp4-reductions")
    else:
        sources = (controls,)
    extra = 256 if mode == "bf16" else 320
    failures = set()
    for source in sources:
        for cap, suffix in ((0, "-0"), (128, ""), (extra, f"-{extra}")):
            name = "quality-vllm"+suffix
            if holdout:
                verify_profile(DATA, source.name, cap, name)
            root = PREVIOUS.parent if cap == 256 else source
            _, reference = audit(mode, name, panel, controls=root)
            correct, _ = score(tokenizer, *tasks, reference)
            missed = []
            for j, items in enumerate(tasks):
                for i, item in enumerate(items):
                    if correct[j][i] and not new[j][i]:
                        first, = differences([(streams[i][j], reference[i][j])])
                        missed.append((item["id"], first))
            if missed:
                print(source.name, cap, "missed with first difference", missed)
                failures.update(missed)
    return failures


def check_sweep(folder, parts):
    # The native width differs from the one that FA2 uses for this
    # partition count. Check both references on the same page permutations.
    width = 2 if parts == 8 else 1
    for label, reference in ((0, width), (parts, 3-width)):
        sweep = read(folder, f"sweep-{label}")
        if (sweep["reference_batch"] != reference or sweep["lengths"] != 1024
                or sweep["elements"] != 1024*4096*width or sweep["cache_mismatches"]
                or sweep["failed_cache_lengths"] or sweep["vllm"] != "0.35.0"
                or sweep["gpu"] != "NVIDIA GeForce RTX 5060 Ti"):
            raise ValueError("invalid cache or FA2 sweep")
        if label and (sweep["mismatches"] or sweep["failed_lengths"]):
            raise ValueError("different attention at the matched partition count")
        if not label and (not sweep["mismatches"] or not sweep["failed_lengths"]):
            raise ValueError("missing width-dependent FA2 difference")
        print(parts, "FA2 width", reference, "BF16 mismatches", sweep["mismatches"])


def check(mode, model):
    panel = cases(model)
    base = lifetimes(mode, panel, EIGHT, "base", BASE)
    print(mode, "previous first differences", differences(base))
    timing = schedule(model, False)
    control, reference = audit(mode, "vllm-0", timing)
    print("vLLM", control)
    stable = lifetimes(mode, panel, STABLE, "trial", CURRENT)
    if mode == "bf16" and stable != base:
        raise ValueError("BF16 peer replay changed")
    for parts, worker in WORKERS.items():
        folder = PREVIOUS/f"split{parts}"
        check_sweep(folder, parts)
        trial = lifetimes(mode, panel, folder, "trial", worker)
        # The previous single decode used eight partitions, paired used four.
        unchanged = int(parts == 4)
        if any(a[unchanged] != b[unchanged] for a, b in zip(base, trial, strict=True)):
            raise ValueError("same partition count changed output")
        if mode == "nvfp4":
            if any(a != b for a, b in trial):
                raise ValueError("partition choice did not isolate peer lifetime")
            if parts == 8 and stable != trial:
                raise ValueError("deployed path differs from fixed-eight replay")
        print(parts, "first differences", differences(trial))
        metrics, outputs = audit(mode, "timing-final", timing, candidate=folder,
                                 worker=worker, bf16_cap=256)
        if outputs != reference:
            raise ValueError("changed timing tokens")
        print(parts, metrics)
        quality(mode, model, folder, worker, False)
        if mode == "nvfp4":
            quality(mode, model, folder, worker, True)

    metrics, outputs = audit(mode, "timing-final", timing, candidate=STABLE, worker=CURRENT, bf16_cap=256)
    if outputs != reference:
        raise ValueError("production timing streams differ from vLLM")
    print("selected", metrics)
    failures = quality(mode, model, STABLE, CURRENT, False)
    if mode == "nvfp4":
        failures.update(quality(mode, model, STABLE, CURRENT, True))
    return failures


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bf16", "nvfp4"))
    parser.add_argument("model", type=Path)
    parser.add_argument("--require-parity", action="store_true")
    args = parser.parse_args()
    if check(args.mode, args.model) and (args.mode == "bf16" or args.require_parity):
        raise SystemExit("missed an answer solved by a vLLM control")
