"""Compare two package turn limits on matched service traces and foreground cancellations."""

import argparse
import json
from pathlib import Path
from statistics import median

from tests.benchmarks.dspark.decode_report import trace_bytes
from tests.benchmarks.decoder_contention.coincident_report import percentile95
from tests.benchmarks.stage_composition.whole_release_report import service_trials, rates


def compare(reference, controls, candidates, cancellations):
    paths = [p.resolve() for p in [*controls, *candidates]]
    if len(set(paths)) != len(paths):
        raise ValueError("each service start must have a distinct trace")
    frozen = service_trials(reference)
    result = {}
    rounds = {}
    raw = json.loads(trace_bytes(cancellations))
    prompt = next(row for row in frozen.values() if row["id"] == raw["prompt"])
    expected = prompt["token_ids"][0][:8]
    fixed = raw["previous"][0]["grant"]
    for name, traces, replays in (("control", controls, raw["previous"]), ("candidate", candidates, raw["current"])):
        starts, pooled = [], {}
        for path in traces:
            rows = service_trials(path)
            if rows.keys() != frozen.keys() or any(
                row[k] != frozen[key][k] for key, row in rows.items() for k in ("token_ids", "input_ids")
            ):
                raise ValueError(f"{path}: frozen requests or token IDs differ")
            stats = rates(rows)
            if all(row.get("slice_rounds") for row in rows.values()):
                totals = {key: sum(row["slice_rounds"]) for key, row in rows.items()}
                if rounds and rounds != totals:
                    raise ValueError(f"{path}: verifier rounds changed for a frozen request")
                rounds = totals
                stats["slices"] = sum(len(row["slice_rounds"]) for row in rows.values())
                stats["verification_rounds"] = sum(totals.values())
            starts.append(dict(trace=path.name, **stats))
            pooled.update({(len(starts), key): row for key, row in rows.items()})
        if not all(run["grant"] == fixed and run["foreground_tokens"] == expected for run in replays):
            raise ValueError(f"{name}: foreground result or reserved memory changed")
        requests = [r for run in replays for r in run["requests"]]
        times = {}
        for field in ("cancel_ack_ms", "cancel_final_ms", "next_dispatch_ms", "next_response_ms"):
            values = [row[field] for row in requests]
            times[field] = dict(median=median(values), p95=percentile95(values))
        result[name] = dict(starts=starts, exact_requests=len(pooled), pooled=rates(pooled),
                            cancellations=len(requests), cancellation_timing=times)
    result["fixed_mib"] = fixed
    result["background_tokens"] = raw["background_tokens"]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path, help="frozen service trace")
    p.add_argument("cancellations", type=Path, help="JSON from the cancellation benchmark")
    p.add_argument("--control", type=Path, nargs="+", required=True)
    p.add_argument("--candidate", type=Path, nargs="+", required=True)
    args = p.parse_args()
    print(json.dumps(compare(args.reference, args.control, args.candidate, args.cancellations), indent=2))
