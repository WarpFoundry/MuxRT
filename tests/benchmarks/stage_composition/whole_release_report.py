"""Recheck the paired decode and request measurements for whole optimized releases."""

import argparse
import hashlib
from pathlib import Path
import json

from tests.benchmarks.dspark.decode_report import load, paired, throughput, trace_bytes


def rates(trials):
    rows = trials.values()
    return dict(
        decode_tok_s=throughput(rows),
        request_tok_s=sum(row["decode_tokens"] + 1 for row in rows)
        / sum(row["elapsed_s"] for row in rows),
    )


def service_trials(path):
    rows = [json.loads(line) for line in trace_bytes(path).splitlines()]
    # Service traces carry one sequence per row. The paired report expects a batch dimension.
    for row in rows:
        row["token_ids"] = [row["token_ids"]]
    return load(path, raw="\n".join(map(json.dumps, rows)).encode())


def request_policy(trace):
    stem = trace.name.removesuffix(".gz").removesuffix(".jsonl")
    receipt = trace.with_name(stem + "-receipt.json")
    if not receipt.is_file():
        return None
    metadata = json.loads(receipt.read_text())
    policy = metadata.get("request_policy")
    if policy is None:
        return None
    if metadata["trace_sha256"] != hashlib.sha256(trace.read_bytes()).hexdigest():
        raise ValueError(f"request policy receipt belongs to a different trace: {trace}")
    return (policy["task"], policy["max_output_tokens"], frozenset(policy["explicit_stop_ids"]),
            policy.get("trace_worker_steps", False))


def historical_highs(reference, prior_rates, traces, candidate, root):
    best = {metric: dict(value=value, source="frozen reference") for metric, value in prior_rates.items()}
    current_policy = request_policy(candidate)
    for trace in traces:
        path = trace.resolve()
        if path == candidate.resolve():
            raise ValueError(f"the candidate cannot serve as its own history: {path}")
        prior_policy = request_policy(path)
        if current_policy is not None and prior_policy is not None and current_policy != prior_policy:
            raise ValueError(f"historical trace used a different generation request policy: {path}")
        saved = service_trials(path)
        if saved.keys() != reference.keys() or any(
            saved[key][field] != row[field]
            for key, row in reference.items()
            for field in ("input_ids", "token_ids")
        ):
            raise ValueError(f"historical trace differs from the frozen inputs or outputs: {path}")
        for metric, value in rates(saved).items():
            if value > best[metric]["value"]:
                source = path.relative_to(root) if path.is_relative_to(root) else path
                best[metric] = dict(value=value, source=str(source))
    return best


def main():
    root = Path(__file__).resolve().parents[3]
    directory = root / "tests/evidence/stage-composition/whole-release"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=directory)
    parser.add_argument("--prior-runs", type=Path, nargs="+", default=[], metavar="DIRECTORY",
                        help="compare each metric with its highest matched historical observation")
    parser.add_argument("--prior-panel", nargs=2, action="append", default=[], metavar=("PANEL", "TRACE"),
                        help="include a matched single-panel service replay in the historical highs")
    parser.add_argument("--require-highs", action="store_true",
                        help="exit unsuccessfully if either rate falls below a historical high")
    args = parser.parse_args()
    if args.require_highs and not args.prior_runs:
        parser.error("--require-highs needs at least one --prior-runs directory")
    if any(p.resolve() == args.runs.resolve() for p in args.prior_runs):
        parser.error("the candidate cannot serve as its own history")
    history = json.loads((directory.parent / "summary.json").read_text())["panels"]
    references = {name: root / row["reference"] for name, row in history.items()}
    references["08b-long"] = directory / "reference-08b-long.jsonl.gz"
    extra = {name: [] for name in references}
    for name, trace in args.prior_panel:
        if name not in extra:
            parser.error(f"unknown historical panel: {name}")
        extra[name].append(Path(trace))
    summary = {}
    for name, reference in sorted(references.items()):
        old = load(reference)
        path = args.runs / f"{name}.jsonl.gz"
        current = service_trials(path)
        comparison = paired(old, current)
        if comparison["exact_requests"] != len(old):
            raise ValueError(f"candidate output differs from the frozen output: {name}")
        summary[name] = dict(
            reference=str(reference.relative_to(root)),
            replay=path.name,
            prior=rates(old),
            current=rates(current),
            **comparison,
        )
        if args.prior_runs or extra[name]:
            traces = [archive / path.name for archive in args.prior_runs] + extra[name]
            best = historical_highs(old, summary[name]["prior"], traces, path, root)
            for metric, record in best.items():
                record["delta_tok_s"] = summary[name]["current"][metric] - record["value"]
            summary[name]["historical_highs"] = best
    print(json.dumps(summary, indent=2))
    if args.require_highs and any(
        record["delta_tok_s"] < 0
        for panel in summary.values() for record in panel["historical_highs"].values()
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
