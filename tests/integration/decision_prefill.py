"""Check decision scores across scheduler time slices and incremental page grants."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import tempfile

from tests.runtime.package_checkpoints import serve
from tests.integration.service import ROOT, call


def run(catalog, root, *, sliced, empty_pool):
    cfg = deepcopy(catalog)
    (plan,) = cfg["plans"]
    if sliced:
        cfg["step_slice_ms"] = 1
    else:
        cfg.pop("step_slice_ms", None)
    if empty_pool:
        (device,) = plan["compute"]
        pool = plan["options"]["kv_pool_mib"]
        plan["resident_mib"][device] -= pool
        plan["cache_growth_mib"] = {device: pool}
    rows = {}
    with serve(root, cfg, os.environ.copy()) as sock:
        for name, suffix in [("short", ""), ("long", " red" * 137)]:
            job = dict(
                id=name,
                task="classify",
                plan=plan["id"],
                trace=True,
                input=dict(
                    state="The parcel was delivered to Marie." + suffix,
                    question="Who received the parcel?",
                    options=["David", "Marie"],
                ),
            )
            result = call(sock, job)
            assert "ok" in result, result
            ticks = [t for t in result["trace"] if t["phase"] == "prefill"]
            if sliced:
                assert all(t["resources"]["step_budget_ms"] == 1 for t in ticks)
            rows[name] = dict(
                output=result["ok"],
                blocks=[t["tokens"] for t in ticks],
                grants=sum(t["phase"] == "cache_wait" for t in result["trace"]),
            )
            if empty_pool and name == "short":
                assert rows[name]["grants"] > 0
    if not empty_pool:
        # The direct SDK uses the same model step contract and catalog time slice.
        direct = json.loads(
            subprocess.check_output(
                [
                    ROOT / "target/release/examples/stream_input",
                    root / "catalog.json",
                    plan["id"],
                ],
                input=json.dumps(job) + "\n",
                text=True,
                timeout=120,
            )
        )
        assert direct["ok"] == rows["long"]["output"]
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.catalog.read_text())
    (plan,) = [p for p in cfg["plans"] if "classify" in p["tasks"]]
    cfg["plans"] = [plan]
    with tempfile.TemporaryDirectory() as tmp:
        results = {
            label: run(cfg, Path(tmp), sliced=sliced, empty_pool=empty)
            for label, sliced, empty in [
                ("isolated", False, False),
                ("time_slice", True, False),
                ("page_grants", False, True),
                ("combined", True, True),
            ]
        }
    for name, ref in results["isolated"].items():
        blocks = ref["blocks"]
        assert (
            all(n == plan["chunk"] for n in blocks[:-1])
            and 0 < blocks[-1] <= plan["chunk"]
        )
        for label, cases in results.items():
            assert (
                cases[name]["output"] == ref["output"]
                and cases[name]["blocks"] == blocks
            ), (label, name, cases[name], ref)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
