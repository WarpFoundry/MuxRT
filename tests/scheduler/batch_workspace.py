"""Verify batch selection and per-domain charge against a constrained GPU deployment."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import tempfile

from tests.integration.service import ROOT, chat


def run(catalog, jobs):
    data = "".join(json.dumps(job) + "\n" for job in jobs)
    proc = subprocess.run([ROOT/"target/release/muxrt", "run", catalog], input=data, text=True,
                          capture_output=True, check=True, timeout=180)
    rows = {r["id"]: r for r in map(json.loads, proc.stdout.splitlines())}
    assert len(rows) == len(jobs) and all("ok" in r for r in rows.values()), rows.keys()
    return rows


def measure(catalog):
    config = json.loads(catalog.read_text())
    plan, = [p for p in config["plans"] if p.get("decode_batch") == 4]
    gpu, = plan["compute"]
    jobs = [chat(str(i), "Copy exactly: " + ("red blue green gold " * (10+i)), 24) for i in range(4)]
    control = {job["id"]: run(catalog, [job])[job["id"]]["ok"] for job in jobs}
    records = []
    for limit in [1,2,4]:
        config["devices"][gpu] = (plan["resident_mib"][gpu] + len(jobs)*plan["session_mib"][gpu]
                                 + plan["batch_work_mib"][limit-1][gpu])
        # Keep relative plugin/weight paths rooted in the supplied catalog's directory.
        with tempfile.NamedTemporaryFile(dir=catalog.parent, suffix=".json", mode="w+") as f:
            json.dump(config, f)
            f.flush()
            rows = run(f.name, jobs)
        turns = {}
        for key, row in rows.items():
            assert row["ok"] == control[key]
            for tick in row["trace"]:
                size = (tick["resources"] or {}).get("batch_requests",1)
                assert tick["reserved_work_mib"] == plan["batch_work_mib"][size-1]
                turns[tick["dispatch_us"]] = size
        assert max(turns.values()) == limit, turns
        records.append(dict(device_budget_mib=config["devices"][gpu], max_width=limit,
                            dispatches_by_width=dict(Counter(turns.values()))))
    return dict(plan=plan["id"], batch_work_mib=plan["batch_work_mib"], token_ids={k:v["token_ids"] for k,v in control.items()},
                all_match_standalone=True, runs=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog",type=Path)
    p.add_argument("report",type=Path)
    args = p.parse_args()
    args.report.write_text(json.dumps(measure(args.catalog), indent=2)+"\n")
