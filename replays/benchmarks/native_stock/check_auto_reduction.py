"""Verify one installed worker and descriptor against both precision-specific releases."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from check_answer_likelihood import BF16, NVFP4, ROOT, identity, read
from check_full_post import FOLDER, serial_rates
from check_serial import GRANTS, serial_panel
from check_staggered import audit, schedule

RESULT = ROOT/"auto"
WORKER = "e9dbf5c9d03cf498b8321b558a4a97a266fbd3a3e0cdeeac8840e858bfd22b7b"
PLUGIN = "f0ac766e339cc2afd18c535718282a29128cbd7f2171450f9b5dd1329ac66f6e"


def receipt(mode, name, subdir=Path()):
    old = BF16 if mode == "bf16" else NVFP4
    previous = read(old/subdir, mode+"-"+name)
    run = read(RESULT/subdir, mode+"-"+name)
    if (run["worker"] != WORKER or run["plugin"] != PLUGIN
            or run["bf16_reduction"] != ("full" if mode == "bf16" else None)
            or any(run[k] != v for k, v in previous.items() if k not in ("worker", "plugin", "trials"))):
        raise ValueError("deployment changed beyond descriptor and worker")
    for before, after in zip(previous["trials"], run["trials"], strict=True):
        if [r["tokens"] for r in before] != [r["tokens"] for r in after]:
            raise ValueError("generated tokens changed")
    return run


def check(mode, model):
    run = receipt(mode, "serial")
    if identity(model)["files"] != run["files"]:
        raise ValueError("different checkpoint")
    serial_rates(serial_panel(run["tokenizer"]), run, read(ROOT, mode+"-vllm"))
    panel = schedule(model, False)
    options = dict(worker=WORKER, bf16_cap=256, resident=GRANTS[mode])
    control = dict(controls=FOLDER, full_reduction=True) if mode == "bf16" else {}
    receipt(mode, "timing-final")
    rates, actual = audit(mode, "timing-final", panel, candidate=RESULT, **options)
    ref, expected = audit(mode, "vllm-0", panel, **control)
    print(mode, rates, ref)
    if actual != expected or any(rates[k] <= ref[k] for k in ("incoming_tokens_per_s", "ongoing_tokens_per_s")):
        raise ValueError("mixed regression")
    for held in (False, True):
        folder = Path("holdout") if held else Path()
        receipt(mode, "quality-final", folder)
        _, pairs = audit(mode, "quality-final", schedule(model, True, holdout=held),
                         candidate=RESULT/folder, **options)
        print(mode, "independent" if held else "original", len(pairs)*2, "unchanged streams")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bf16", type=Path)
    parser.add_argument("nvfp4", type=Path)
    args = parser.parse_args()
    plugin = Path(__file__).resolve().parents[3]/"extensions/dense-cuda/qk-norm/plugin.json"
    if sha256(plugin.read_bytes()).hexdigest() != PLUGIN:
        raise ValueError("different shipped descriptor")
    for mode, model in vars(args).items():
        check(mode, model)
