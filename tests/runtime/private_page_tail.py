"""Replay sub-page prefill on a 4B GPU checkpoint, including eviction of shared snapshots."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from tests.scheduler.device_headroom import catalog
from tests.integration.service import ROOT


def replay(model, python, root, layout):
    runs = {}
    control = None
    for label, ceiling, shared in (("control", 4, False), ("tight", 2, False),
                                   ("evict_snapshot", 2, True)):
        config = catalog(model, "--python", python, "--gpu-only", "--context", "128",
                         "--chunk", "16", "--kv-page-tokens", "64", "--kv-format", layout,
                         "--kv-pool-mib", str(ceiling),
                         *(["--prefix-share-scope", "regression", "--prefix-cache-mib", "256"]
                           if shared else []))
        plan, = config["plans"]
        device, = plan["compute"]
        plan["resident_mib"][device] -= plan["options"]["keep_mib"] - 2048
        plan["options"]["keep_mib"] = 2048
        path = root / "catalog.json"
        path.write_text(json.dumps(config))
        inputs = dict(input_ids=list(range(20, 84)), select_ids=[17, 18, 19])
        if shared:
            inputs["prefix_share_scope"] = "regression"
        job = dict(id=label, task="next-token", input=inputs, trace=True)
        row = json.loads(subprocess.check_output([ROOT / "target/release/muxrt", "run", path],
                         input=json.dumps(job) + "\n", text=True, timeout=120))
        assert "ok" in row, row
        if control is None:
            control = row["ok"]
        assert row["ok"] == control
        chunks = [step["tokens"] for step in row["trace"]]
        assert chunks == [16] * 4, chunks
        stats = row["trace"][-1]["resources"]
        pages = stats["kv_pages"]
        assert pages["tail_copies"] == 0 and pages["tail_extensions"] == 24, stats
        assert pages["allocated_bytes"] == (2097152 if layout == "native" else 1064960)
        evictions = stats.get("prefix_evictions", 0)
        assert evictions == (3 if shared else 0), stats
        runs[label] = dict(budget_bytes=pages["budget_bytes"], allocated_bytes=pages["allocated_bytes"],
                           chunks=chunks, tail_copies=pages["tail_copies"], tail_extensions=pages["tail_extensions"],
                           prefix_evictions=evictions, output=row["ok"])
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "python", "report"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = {layout: replay(args.model.resolve(), args.python.resolve(), Path(tmp), layout)
                  for layout in ("native", "int8-token-head")}
    args.report.write_text(json.dumps(result, indent=2) + "\n")
