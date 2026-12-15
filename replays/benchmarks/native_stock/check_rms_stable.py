"""Check FP32 compensation against the FP64 oracle and independent controls."""
import argparse
import json
from pathlib import Path

from check_rms_holdout import WORKERS, evaluate
from check_rms_oracle import FOLDER, errors, quality
from check_staggered import audit, schedule

STABLE = FOLDER/"stable"
PROBE = "e46a5101265ac6708d478138bb967da7a2635e963c65c8be597b386975d9dcae"
WORKER = "ac8e596afbd81cc71d856ab23dc0307a51bfe7d4340c5ab46ae0f20b4964d4ca"


def check(model):
    old = errors(model)
    current = errors(model, STABLE, PROBE)
    for site, record in current.items():
        if any(record[key] != old[site][key] for key in ("rows", "baseline")):
            raise ValueError("RMS probe changed the live control")
        if any(record["refined"]):
            raise ValueError(f"BF16 or NVFP4 mismatch at {site}")

    panel = schedule(model, False)
    _, reference = audit("nvfp4", "vllm-0", panel)
    stats, outputs = audit("nvfp4", "timing-final", panel, candidate=STABLE, worker=WORKER)
    if outputs != reference:
        raise ValueError("timing output changed")
    original = quality(model, STABLE, WORKER)
    independent = evaluate(model, workers=dict(WORKERS, stable=WORKER))
    return dict(errors=current, timing=stats, calibration=original, holdout=independent["stable"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--require-parity", action="store_true")
    args = parser.parse_args()
    report = check(args.model)
    print(json.dumps(report, indent=2))
    lost = any(any(v["lost"]) for k, v in report["calibration"].items() if "vllm" in k)
    if args.require_parity and (lost or report["holdout"]["missed"]):
        raise SystemExit("missed an item on the calibration or independent panel")
