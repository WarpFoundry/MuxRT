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


def paired_arrivals(runs, roles):
    """Compare acceptance and first dispatch for two peers released at each audio boundary."""
    left, right = roles
    if left == right:
        raise ValueError("choose two different peer roles")
    rows = []

    def first(pair):
        if pair[left] == pair[right]:
            return "same_microsecond"
        return min(pair, key=pair.get)

    for start, run in enumerate(runs, 1):
        if run["peer_arrivals"] != "coincident":
            raise ValueError("paired arrivals require the coincident workload")
        by_due = {}
        for peer in run["peers"]:
            if peer["role"] in roles:
                pair = by_due.setdefault(peer["due_s"], {})
                if peer["role"] in pair:
                    raise ValueError("duplicate peer at one boundary")
                pair[peer["role"]] = peer
        if set(by_due) != {chunk["due_s"] for chunk in run["audio_chunks"]}:
            raise ValueError("missing peer arrivals at an audio boundary")
        for due, pair in sorted(by_due.items()):
            if set(pair) != set(roles):
                raise ValueError("incomplete peer pair")
            accepted = {role: pair[role]["accepted_us"] for role in roles}
            dispatched = {role: pair[role]["first_dispatch_us"] for role in roles}
            if any(dispatched[r] < accepted[r] for r in roles):
                raise ValueError("dispatch precedes acceptance")
            # Positive only when both acceptances precede either dispatch.
            gap = min(dispatched.values()) - max(accepted.values())
            rows.append(dict(start=start, due_s=due, both_waiting_us=gap,
                             accepted_first=first(accepted), dispatched_first=first(dispatched)))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="uncompressed four-task mixed replay JSON files")
    parser.add_argument("--role", choices=("decision", "generation", "embedding", "asr"), default="decision")
    parser.add_argument("--pair", nargs=2, choices=("decision", "generation", "embedding"),
                        help="compare the two peers at each coincident arrival")
    args = parser.parse_args()
    runs = [json.loads(p.read_bytes()) for p in args.runs]
    result = paired_arrivals(runs, args.pair) if args.pair else report(runs, args.role)
    print(json.dumps(result, indent=2))
