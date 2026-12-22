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


def strategy_args(args):
    """Only the offline planner receives strategy programs. Keep selection replayable."""
    options = []
    for flag, paths in (("--propose-with", args.propose_with), ("--search-with", args.search_with)):
        for path in paths:
            options.extend([flag, path])
    for route in args.pipeline_with:
        if len(route) < 2:
            raise ValueError("pipeline requires a name and at least one executable")
        options.extend(["--pipeline-with", *route])
    if options:
        options.insert(0, "--include-default-plans")
    if args.strategy_file:
        descriptor = args.strategy_file.resolve(strict=True)
        if not descriptor.is_file():
            raise ValueError("expected a strategy file")
        options.extend(["--strategy-file", descriptor])
    if args.decode_first:
        options.append("--decode-first")
    if args.event_trials:
        options.append("--event-trials")
    if args.calibrate_with:
        options.extend(["--calibrate-with", args.calibrate_with])
    if getattr(args, "attention", None):
        options.extend(["--attention", args.attention])
    if options and (args.pairs or getattr(args, "trials", None)):
        raise ValueError("cannot change strategies on prebuilt pairs or restored selections")
    return options


def protected_graphs(directory, names):
    """Resolve every previous physical plan before starting expensive builds."""
    if directory is None:
        return {}
    result = {}
    for name in names:
        build, preview = directory/name/"build.json", directory/name/"sources.json"
        if build.exists() and preview.exists():
            raise ValueError(f"ambiguous protected plan for {name}")
        if preview.exists():
            record = json.loads(preview.read_bytes())
            if record["schema"] != "decoder-sources-v1":
                raise ValueError(f"invalid preview for {name}")
            graph = record.get("physical_plan_sha256")
            if "tuning" in record:
                tuned = record["tuning"]["graph_sha256"]
                if "physical_plan_sha256" in record and graph != tuned:
                    raise ValueError(f"inconsistent protected plan for {name}")
                graph = tuned
            weights = record["checked"]["weights_sha256"]
            if weights != record["files"]["package/weights.bin"]:
                raise ValueError(f"inconsistent protected weights for {name}")
        else:
            artifact = json.loads(build.read_bytes())["selection"]["artifact"]
            graph, weights = artifact["graph_sha256"], artifact["weights_sha256"]
        if any(not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)
               for value in (graph, weights)):
            raise ValueError(f"invalid protected graph or weights for {name}")
        result[name] = (graph, weights)
    return result


def run(args):
    names = [name for name, _ in args.workload]
    if (len(set(names)) != len(names) or len(names) < 2
            or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) for name in names)):
        raise ValueError("provide two or more distinct workload names")
    trials = getattr(args, "trials", None)
    if trials:
        for name in names:
            receipts = [trials/name/file for file in ("sources.json", "sources.json.gz")]
            if not any(path.is_file() for path in receipts):
                raise ValueError(f"missing measured preview receipt for {name}")
            if all(path.exists() for path in receipts):
                raise ValueError(f"ambiguous measured preview receipt for {name}")
    if not args.pairs and not trials and args.max_session_mib <= 0:
        raise ValueError("expected positive session budget")
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    release = args.bundle_output
    if release and (release.exists() or release.is_symlink()):
        raise FileExistsError(release)
    if release and (release.resolve().is_relative_to(args.output.resolve())
                    or args.output.resolve().is_relative_to(release.resolve())):
        raise ValueError("separate the bundle and report directories")
    strategies = strategy_args(args)
    if args.protect_from and (args.pairs or trials):
        raise ValueError("cannot change protection on prebuilt pairs or restored selections")
    protected = protected_graphs(args.protect_from, names)
    args.output.mkdir(parents=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        return collect(args, Path(tmp), strategies, protected)


def collect(args, staging, strategies, protected):
    release = args.bundle_output
    workloads = []
    eligible = True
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
            elif getattr(args, "trials", None):
                pair = work/"pair"
                subprocess.run([args.verifier or args.optimizer, "restore-decoder-v1",
                                "--muxrt", args.host, "--optimizer", args.optimizer,
                                "--checkpoint", source, "--capacity", str(CAPACITY),
                                "--trials", args.trials/name, "--output", pair], check=True)
            else:
                pair = work/"pair"
                guard = ["--protect-graph", protected[name][0]] if name in protected else []
                subprocess.run([args.optimizer, "decoder-v1", "--muxrt", args.host,
                                "--checkpoint", source, "--capacity", str(CAPACITY),
                                "--auto-tune", "--max-session-mib", str(args.max_session_mib),
                                *strategies, *guard, "--audit-weights", "--keep-exports", *(["--text"] if release else []),
                                "--output", pair], check=True)
            job = argparse.Namespace(**vars(args))
            job.protected_graph, job.protected_weights = protected.get(name, (None, None))
            job.source, job.panel, job.converted_labels = source, panel, labels
            job.pair, job.output = pair, output
            # A valid negative result is needed for the cross-workload diagnosis.
            status = graph_qualification.run(job)
            if status != 0:
                eligible = False
            primary = json.loads((pair/"pair.json").read_bytes())["planned_from"]
            trials = (pair/primary/"competition/trials.json").read_bytes()
            (output/"trials.json.gz").write_bytes(gzip.compress(trials, mtime=0))
            shutil.copyfile(pair/"weight-audit.json", output/"weight-audit.json")
            if labels:
                labels = shutil.copyfile(labels, output/"labels.json.gz")
            deployment = pair/"onnx"
            if release and eligible and not args.pairs:
                # Retain only one measured deployment across temporary pair cleanup.
                deployment = deployment.rename(staging/name)
            workloads.append((name, labels or LABELS, output, deployment))
    command = [args.verifier or args.optimizer]
    if release and eligible:
        command.extend(["promote-decoder-suite-v1", "--bundle-runtime", args.host, "--output", release])
    else:
        command.extend(["check-decoder-suite-v1", "--require-selection"])
    for name, labels, output, deployment in workloads:
        command.extend(["--workload", name, labels, output])
        if release and eligible:
            command.append(deployment)
    result = subprocess.run(command, stdout=subprocess.PIPE)
    if result.returncode not in (0, 1):
        result.check_returncode()
    report = json.loads(result.stdout)
    if report["passed"] is not (result.returncode == 0) or report["passed"] != eligible:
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
    for role in ("propose", "search"):
        parser.add_argument(f"--{role}-with", action="append", type=Path, default=[], metavar="EXECUTABLE",
                            help="add a trusted offline strategy to the built-in candidates")
    parser.add_argument("--pipeline-with", action="append", nargs="+", default=[], metavar="ITEM",
                        help="add a trusted named pipeline of offline executables")
    parser.add_argument("--attention", choices=("eager", "sdpa"),
                        help="checkpoint capture mode for fresh builds only")
    parser.add_argument("--strategy-file", type=Path,
                        help="use one trusted AxonMill strategy descriptor for every fresh paired build")
    parser.add_argument("--protect-from", type=Path, metavar="SUITE_OR_PREVIEWS",
                        help="remeasure each workload's previous physical plan and guard both phases")
    parser.add_argument("--decode-first", action="store_true", help="rank eligible plans by continuation speed")
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--event-trials", action="store_true",
                             help="offer native event timing proposals during each offline build")
    calibration.add_argument("--calibrate-with", type=Path, metavar="COLLECTOR",
                        help="run offline calibration separately on each graph with a trusted CUPTI collector")
    parser.add_argument("--bundle-output", type=Path,
                        help="deliver native text bundles only if every paired workload passes")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trials", type=Path, help="restore measured previews from per-workload trial reports")
    mode.add_argument("--pairs", type=Path, help="use prebuilt measured pairs stored under their workload names")
    mode.add_argument("--max-session-mib", type=int, help="auto-tune temporary pairs with this workspace budget")
    try:
        raise SystemExit(run(parser.parse_args()))
    except (ValueError, OSError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
