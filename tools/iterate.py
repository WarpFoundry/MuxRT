"""Build and evaluate one candidate in isolation and emit the measured acceptance decision."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "bank", "flat", "agent", "teacher", "baseline", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--keep", type=float, default=1.0)
    p.add_argument("--int8", action="store_true")
    p.add_argument("--min-score", type=float, required=True)
    p.add_argument("--max-prefill-ratio", type=float, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("use an unused result directory")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        folder = Path(tmp) / "candidate"
        folder.mkdir()
        variant = folder / "weights"
        report = folder / "measurement"
        cmd = [
            sys.executable,
            root / "variant.py",
            a.base,
            variant,
            "--keep",
            str(a.keep),
        ]
        if a.int8:
            cmd.append("--int8")
        subprocess.run(cmd, check=True)
        subprocess.run(
            [
                sys.executable,
                root / "fidelity.py",
                a.base,
                a.bank,
                a.flat,
                a.agent,
                report,
                "--teacher",
                a.teacher,
                "--variant",
                variant,
            ],
            check=True,
        )
        result = json.loads((report / "report.json").read_text())
        baseline = json.loads(a.baseline.read_text())
        if result["score"]["panel_sha256"] != baseline["score"]["panel_sha256"]:
            raise ValueError("baseline and candidate must use the same scored panel")
        ratio = result["prefill_s"] / baseline["prefill_s"]
        score = result["score"]["score"]
        with a.teacher.open("rb") as stream:
            teacher_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if baseline.get("teacher_sha256", teacher_hash) != teacher_hash:
            raise ValueError("teacher cache does not match the measured baseline")
        decision = dict(
            accepted=score >= a.min_score and ratio <= a.max_prefill_ratio,
            score=score,
            prefill_ratio=ratio,
            target_score=a.min_score,
            max_prefill_ratio=a.max_prefill_ratio,
            teacher_sha256=teacher_hash,
            plan_quality={"suite": result["score"]["panel_sha256"], "score": score},
        )
        (folder / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
        folder.rename(a.out)
        print(json.dumps(decision))


if __name__ == "__main__":
    main()
