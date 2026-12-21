"""Build or reuse measured decoder pairs and qualify them serially on one GPU."""
import argparse
import gzip
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from . import graph_panel, graph_qualification
from .graph_quality import CAPACITY, LABELS


def run(args):
    names = [name for name, _ in args.workload]
    if (len(set(names)) != len(names) or len(names) < 2
            or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) for name in names)):
        raise ValueError("provide two or more distinct workload names")
    if not args.pairs and args.max_session_mib <= 0:
        raise ValueError("expected positive session budget")
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    command = [args.verifier or args.optimizer, "check-decoder-suite-v1", "--require-selection"]
    for name, checkpoint in args.workload:
        source = Path(checkpoint)
        output = args.output/name
        print("qualifying", name, file=sys.stderr, flush=True)
        with TemporaryDirectory(dir=args.output) as tmp:
            work = Path(tmp)
            panel, labels = args.panel, None
            if not source.samefile(args.original):
                graph_panel.convert(panel, args.original, source, work/"converted")
                panel, labels = work/"converted/panel.json", work/"converted/labels.json.gz"
            if args.pairs:
                pair = args.pairs/name
            else:
                pair = work/"pair"
                subprocess.run([args.optimizer, "decoder-v1", "--muxrt", args.host,
                                "--checkpoint", source, "--capacity", str(CAPACITY),
                                "--auto-tune", "--max-session-mib", str(args.max_session_mib),
                                "--audit-weights", "--keep-exports", "--output", pair], check=True)
            job = argparse.Namespace(**vars(args))
            job.source, job.panel, job.converted_labels = source, panel, labels
            job.pair, job.output = pair, output
            # A valid negative result is needed for the cross-workload diagnosis.
            graph_qualification.run(job)
            primary = json.loads((pair/"pair.json").read_bytes())["planned_from"]
            trials = (pair/primary/"competition/trials.json").read_bytes()
            (output/"trials.json.gz").write_bytes(gzip.compress(trials, mtime=0))
            shutil.copyfile(pair/"weight-audit.json", output/"weight-audit.json")
            if labels:
                labels = shutil.copyfile(labels, output/"labels.json.gz")
            command.extend(["--workload", name, labels or LABELS, output])
    result = subprocess.run(command, stdout=subprocess.PIPE)
    if result.returncode not in (0, 1):
        result.check_returncode()
    if json.loads(result.stdout)["passed"] is not (result.returncode == 0):
        raise ValueError("inconsistent decoder suite result")
    (args.output/"suite.json").write_bytes(result.stdout)
    return result.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "optimizer", "panel", "original", "vllm", "sglang", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--workload", nargs=2, action="append", required=True, metavar=("NAME", "CHECKPOINT"))
    parser.add_argument("--sglang-path", type=Path)
    parser.add_argument("--verifier", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pairs", type=Path, help="use prebuilt measured pairs stored under their workload names")
    mode.add_argument("--max-session-mib", type=int, help="auto-tune temporary pairs with this workspace budget")
    try:
        raise SystemExit(run(parser.parse_args()))
    except (ValueError, OSError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
