"""Separate turns already running at acceptance from later dispatches on the mixed replay's GPU."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .coincident_report import blocking_turns


def report(runs, role):
    requests = []
    overlap = Counter()
    for start, run in enumerate(runs, 1):
        rows = run["audio_chunks"] if role == "asr" else (
            p for p in run["peers"] if p["role"] == role
        )
        for row in rows:
            if "accepted_us" not in row:
                raise ValueError(f"{role} requires a trace with observed acceptance timestamps")
            begin, end = row["accepted_us"], row["first_dispatch_us"]
            if end < begin:
                raise ValueError("dispatch precedes acceptance")
            turns = blocking_turns(run, row, begin, end)
            accounted = Counter()
            previous_end = begin
            for turn in turns:
                dispatch = turn["dispatch_us"]
                if max(begin, dispatch) < previous_end:
                    raise ValueError("overlapping turns cannot be attributed to one serial queue")
                previous_end = min(end, dispatch + turn["turn_us"])
                delta = turn["dispatch_minus_accept_us"]
                order = "in_flight" if delta < 0 else "later_dispatch" if delta > 0 else "same_microsecond"
                accounted[order] += turn["overlap_us"]
                overlap[(turn["role"], order)] += turn["overlap_us"]
            requests.append(dict(start=start, due_s=row["due_s"], wait_us=end - begin,
                                 client_ms=1000 * (row["completed_s"] - row["due_s"]),
                                 overlap_us=accounted, unattributed_us=end - begin - sum(accounted.values()),
                                 turns=turns))
    if not requests:
        raise ValueError(f"no {role} requests")
    return dict(requests=requests, occupancy=[
        dict(role=owner, order=order, overlap_us=micros)
        for (owner, order), micros in sorted(overlap.items())
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="uncompressed four-task mixed replay JSON files")
    parser.add_argument("--role", choices=("decision", "generation", "embedding", "asr"), default="decision")
    args = parser.parse_args()
    print(json.dumps(report([json.loads(p.read_bytes()) for p in args.runs], args.role), indent=2))
