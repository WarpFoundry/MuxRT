"""Check generated CUDA session budgets against actual backing at maximum context."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch
from replays.runtime.text_storage import Instance, inspect_worker


def run(plan):
    worker = Instance(plan)
    (domain,) = plan["compute"]
    context = plan["context"]
    if "classify" in plan["tasks"]:
        task = "classify"
        # Two delimiter positions per empty option plus the state, question and decision markers.
        data = {"state": "", "question": "", "options": [""] * ((context - 3) // 2)}
    else:
        task = "next-token"
        data = {"input_ids": [47] * context, "select_ids": [11, 39]}
    worker.open({"id": "full", "task": task, "input": data})
    session = worker.sessions["full"]
    assert context - 1 <= len(session["ids"]) <= context
    peak = 0
    steps = 0
    while True:
        reply = worker.tick("full")
        steps += 1
        real_bytes = inspect_worker(worker)["private_by_domain"]["full"][domain]
        assert real_bytes <= plan["session_mib"][domain] << 20
        peak = max(peak, real_bytes)
        if reply.get("output") is not None:
            break
    result = reply["output"]
    if task == "classify":
        assert len(result["probabilities"]) == len(data["options"])
    return {
        "reserved_mib": plan["session_mib"][domain],
        "peak_private_bytes": peak,
        "positions": len(session["ids"]),
        "marks": len(session["marks"]),
        "steps": steps,
        "output_sha256": hashlib.sha256(
            json.dumps(result, sort_keys=True).encode()
        ).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "catalog", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report = {}
    for label, path in (("before", args.baseline), ("after", args.catalog)):
        for plan in json.loads(path.read_text())["plans"]:
            if plan["plugin"] != "text":
                continue
            row = run(plan)
            report.setdefault(plan["model"], {})[label] = row
            gc.collect()
            torch.cuda.empty_cache()
    for rows in report.values():
        a, b = rows["before"], rows["after"]
        assert b["reserved_mib"] < a["reserved_mib"]
        assert (
            a["output_sha256"] == b["output_sha256"]
            and a["peak_private_bytes"] == b["peak_private_bytes"]
        )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
