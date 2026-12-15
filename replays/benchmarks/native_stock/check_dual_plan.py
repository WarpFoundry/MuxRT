"""Audit the installed paired plan and the cost of isolating a mixed dispatch."""
from argparse import ArgumentParser
from pathlib import Path

from check_auto_reduction import RESULT, GRANTS, audit, read, schedule
from check_fast_mixed import generation
from check_full_post import FOLDER
from check_peer_fast import FAST, evaluate, reference

ROOT = FAST/"plan"
NATIVE = "ee1ec5a78b2493df5167e7d162b524cfcc11029bd2428a9a3be30f3aaf001d25"
SEPARATE = "5e1ce3316335ba84da07062cb40a0fb4eb2b4f729fb5f0b011e21fa24d51af14"


def timing(mode, model, folder, worker):
    previous = read(RESULT, mode+"-timing-final")
    run = read(folder, mode+"-timing-final")
    if (run["version"] != "MuxRT math-preview" or
            any(run[k] != v for k, v in previous.items() if k not in ("worker", "version", "trials"))):
        raise ValueError("different mixed timing configuration")
    panel = schedule(model, False)
    options = dict(controls=FOLDER, full_reduction=True) if mode == "bf16" else {}
    native, actual = audit(mode, "timing-final", panel, candidate=folder,
                           worker=worker, bf16_cap=256, resident=GRANTS[mode])
    control, expected = audit(mode, "vllm-0", panel, **options)
    metrics = ("incoming_tokens_per_s", "ongoing_tokens_per_s")
    print(mode, folder.name, "matched timing tokens", actual == expected,
          "incoming and ongoing rates", [(native[k], control[k]) for k in metrics])
    return actual == expected and all(native[k] > control[k] for k in metrics)


def check(mode, model):
    serial, expected = reference(mode, model)
    native = ROOT/"native"
    print("default")
    differences, _ = evaluate(mode, serial, expected, "", NATIVE, False, native/"default")
    if differences:
        raise ValueError("default generation differs from solo")
    results = []
    for name, worker in (("native", NATIVE), ("separate", SEPARATE)):
        print("mixed", name)
        folder = ROOT/name
        changed, _ = evaluate(mode, serial, expected, "", worker, True, folder)
        faster = timing(mode, model, folder, worker)
        if name == "native" and not faster:
            raise ValueError("native throughput or timing tokens regressed")
        if name == "separate" and changed:
            raise ValueError("isolated mixed dispatch changed tokens")
        results.append(not changed and faster)
    return results


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bf16", type=Path)
    parser.add_argument("nvfp4", type=Path)
    args = parser.parse_args()
    results = [check(mode, model) for mode, model in vars(args).items()]
    quality = [generation(args.bf16, True, held, folder=ROOT/"native", worker=NATIVE) for held in (False, True)]
    if not all(quality) or not all(row[0] for row in results):
        raise SystemExit("Mixed retention remains open")
