"""Matched four-request bursts on the RTX 5060 Ti."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from check_blind import FOLDER
from check_prefill_slice import events, read
from check_staggered import score
from check_serial import measure as serial_measure
from staggered_panel import four_panel, identity, quality_rows, schedule_digest

ROOT = FOLDER.parent.parent/"four"
SEED = 408024
DIGEST = "c14bf2508f6bfb8f10a9b3233771d5b5be77a76ad6a9ff4ac2880f9e682c968d"
WORKER = "0aebc1ce755300cab35199f1750dbbaaa11de8378d72155b02b768e53c62ccad"
PLUGIN = "1e36aedfb30912da9a6919b6dfa574fe6dbd770aca26317a93e64c0674eb811f"


def measure(panel, trials, native):
    prefill = decode = wall = prompts = generated = wide = 0
    answers = []
    for i, (case, trial) in enumerate(zip(panel, trials, strict=True)):
        group = trial["rows"]
        if len(group) != 4 or any(n != 64 for _, n in case):
            raise ValueError("expected four requests with 64 outputs")
        start = min(r["accepted"] for r in group)
        clocks = []
        dispatches = Counter()
        for j, ((ids, n), row) in enumerate(zip(case, group, strict=True)):
            times = events(row, len(ids), n, max_width=4) if native else row["times"]
            if (len(times) != n or len(row["tokens"]) != n or row["id"] != 4*i+j+1
                    or times[0] <= row["accepted"] or any(a >= b for a, b in zip(times, times[1:]))):
                raise ValueError("invalid burst token stream")
            if native:
                dispatches.update(t[3] for t in row["trace"] if t[0] == "decode" and t[2] == 4)
            clocks.append(times)
            prompts += len(ids)
        if native and (not dispatches or set(dispatches.values()) != {4}):
            raise ValueError("missing four-way decode")
        wide += len(dispatches)
        ready = max(t[0] for t in clocks)
        end = max(t[-1] for t in clocks)
        if min(t[-1] for t in clocks) <= ready or trial["wall_us"] < end-start:
            raise ValueError("invalid overlap or wall time")
        prefill += ready-start
        decode += end-ready
        generated += sum(t > ready for stream in clocks for t in stream[1:])
        wall += trial["wall_us"]
        answers.extend(r["tokens"] for r in group)
    return (prompts*1e6/prefill, generated*1e6/decode, len(answers)*64e6/wall), answers, wide


def controls(engine, burst, panel, tasks, tokenizer, output, passed):
    def isolated(name, count):
        run = read(ROOT, name+"-"+engine)
        single = [[(ids, count)] for group in panel for ids, _ in group]
        base = dict(burst, schedule=schedule_digest(single))
        if engine == "vllm":
            base["runtime"] = dict(base["runtime"], max_tokens=count)
        if any(run[k] != v for k, v in base.items() if k != "trials"):
            raise ValueError("changed isolated settings")
        if count == 64:
            return [r[-1] for r in serial_measure(single, run, engine == "native")]
        first = []
        for i, (case, trial) in enumerate(zip(single, run["trials"], strict=True), 1):
            row, = trial
            if row["id"] != i or len(row["tokens"]) != 1:
                raise ValueError("invalid isolated request")
            if engine == "native":
                events(row, len(case[0][0]), 1, max_width=1)
            first.append(row["tokens"][0])
        return first

    alone = isolated("alone", 64)
    single = isolated("solo", 1)
    names = [item["id"] for pair in zip(*tasks) for item in pair]
    grades, _ = score(tokenizer, *tasks, zip(alone[::2], alone[1::2], strict=True))
    correct = {tasks[j][i]["id"] for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}
    changes = [k for k, a, b in zip(names, alone, output, strict=True) if a[0] != b[0]]
    print(engine, "isolated correct", len(correct), "changed first tokens", changes,
          "changed streams", sum(a != b for a, b in zip(alone, output, strict=True)),
          "one-token control differences", sum(a[0] != b for a, b in zip(alone, single, strict=True)),
          "lost in batch", sorted(correct-passed), "gained in batch", sorted(passed-correct))
    return correct


def audit(mode, model):
    panel = four_panel(model, SEED)
    if schedule_digest(panel) != DIGEST:
        raise ValueError("changed inputs")
    tasks = quality_rows(model, quality_seed=SEED)
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    checkpoint = identity(model)
    return [compare(folder, mode, panel, tasks, tokenizer, checkpoint)
            for folder in (ROOT, ROOT/"reverse")]


def compare(folder, mode, panel, tasks, tokenizer, checkpoint):
    print(folder.name, mode)
    results = []
    for engine in ("vllm", "native"):
        native = engine == "native"
        name = mode+"-"+engine
        run = read(folder, name)
        base = read(FOLDER, name)
        if native:
            base.update(worker=WORKER, plugin=PLUGIN, mixed=False, version="MuxRT 0.1.0",
                        resident={"bf16": 11468, "nvfp4": 5897}[mode])
        else:
            base["runtime"].update(sequences=4, kv_bytes=603979776, blocks=256)
        base["schedule"] = DIGEST
        if (any(run[k] != v for k, v in checkpoint.items()) or
                any(run[k] != v for k, v in base.items() if k != "trials")):
            raise ValueError("changed deployment or settings")
        rates, output, wide = measure(panel, run["trials"], native)
        grades, _ = score(tokenizer, *tasks, zip(output[::2], output[1::2], strict=True))
        passed = {tasks[j][i]["id"] for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}
        print(name, [round(v, 2) for v in rates], list(map(sum, grades)),
              "wide steps "+str(wide) if native else "")
        if mode == "nvfp4":
            alone = controls(engine, run, panel, tasks, tokenizer, output, passed)
            if native and not alone <= passed:
                raise ValueError("native batching lost isolated successes")
        results.append((rates, passed))
    (base, required), (actual, correct) = results
    print("gains %", [round(100*(v/b-1), 2) for v, b in zip(actual, base)],
          "lost", sorted(required-correct), "gained", sorted(correct-required))
    return required <= correct and all(v > b for v, b in zip(actual[:2], base[:2]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("bf16", "nvfp4"):
        parser.add_argument(key, type=Path)
    results = [audit(mode, model) for mode, model in vars(parser.parse_args()).items()]
    if not all(all(pair) for pair in results):
        raise SystemExit("Four-way speed or retention remains open")
