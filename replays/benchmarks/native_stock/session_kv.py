"""Replay three foreground arrivals against one live elastic background."""
import argparse
import gzip
import json
import os
from pathlib import Path

from live_kv import collect


def verify(data):
    files, rows = data["files"], data["rows"]
    if len(files) != 2 or len({f["worker"] for f in files.values()}) != 1:
        raise ValueError("expected two checkpoints on one worker")
    if len({(r["device"], r["budget"]) for r in rows}) != 1:
        raise ValueError("device or budget changed")
    seen, controls = set(), {}
    for row in rows:
        mode, replies = row["mode"], row["replies"]
        bg = replies["held"]
        plan = bg["plan"]
        tokens = bg["ok"]["token_ids"]
        if len(tokens) != 192 or (plan, mode) in seen:
            raise ValueError("duplicate or truncated run")
        seen.add((plan, mode))
        if mode == "control":
            if len(replies) != 1:
                raise ValueError("expected isolated run")
            controls[plan] = tokens
            continue
        if tokens != controls[plan] or len(replies) != 4:
            raise ValueError("changed background or missing request")
        session = mode == "session"
        trace = bg["trace"]
        steps = [s for s in trace if s["tokens"]]
        owner = bg["instance_lifecycle"][plan]
        trim = owner["last_memory_trim"]
        if (trim["confirmed_mib"] != 64 or trim["report"]["cache_released_mib"] != 64
                or trim["domain"] != row["device"]):
            raise ValueError("incorrect physical KV release")

        def allocated(step):
            return step["resources"]["resident_pool_bytes"][row["device"]]["allocated"]

        if allocated(trace[0]) - allocated(trace[-1]) != (64 << 20 if session else 0):
            raise ValueError("incorrect final mapping")
        for key, reply in replies.items():
            waits = [s for s in reply["trace"] if s["phase"] == "cache_wait"]
            expected = 0 if session or key == "front" else 3 if key == "held" else 1
            if len(waits) != expected or any(s["tokens"] for s in waits):
                raise ValueError("unexpected cache wait")
            for state in reply["instance_lifecycle"].values():
                if "last_unload" in state or "last_park" in state:
                    raise ValueError("instance retired")
                if session and "last_cache_grant" in state:
                    raise ValueError("unnecessary restoration")
            if session and reply["instance_lifecycle"][plan]["last_memory_trim"] != trim:
                raise ValueError("repeated background trim")
        times = []
        for key, index in zip(("front", "second", "third"), (12, 72, 132)):
            fg = replies[key]
            if fg["plan"] == plan or fg["ok"]["token_ids"] != controls[fg["plan"]][:4]:
                raise ValueError("changed foreground")
            if not (steps[index - 1]["finish_us"] <= fg["request_accepted_us"]
                    < fg["trace"][-1]["finish_us"] < trace[-1]["dispatch_us"]):
                raise ValueError("missing overlap")
            times.append(round(fg["elapsed_ms"], 3))
        print(plan.split("@")[0], mode, "foreground ms", *times)
    if seen != {(p, m) for p in files for m in ("control", "instance", "session")}:
        raise ValueError("incomplete comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", type=Path, nargs=3, metavar=("HOST", "WORKER", "CATALOG"))
    parser.add_argument("--session-first", action="store_true")
    args = parser.parse_args()
    if args.run:
        if os.getenv("MUXRT_POLICY") != "interactive" or os.getenv("MUXRT_COOPERATIVE_YIELD") != "1":
            parser.error("enable interactive policy and cooperative yields")
        modes = ["instance", "session"]
        if args.session_first:
            modes.reverse()
        panel = collect(*(p.resolve() for p in args.run), modes=["control"] + modes)
        args.output.write_bytes(gzip.compress(json.dumps(panel).encode(), mtime=0))
    verify(json.loads(gzip.decompress(args.output.read_bytes())))
