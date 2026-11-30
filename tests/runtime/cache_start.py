"""Compare cold, on-demand GPU cache grants with a fully reserved deployment."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import tempfile

from tests.integration.service import ROOT


def run(catalog):
    config = json.loads(catalog.read_text())
    plan, = config["plans"]
    device, = plan["compute"]
    maximum = plan["options"]["kv_pool_mib"]
    assert plan["cache_growth_mib"] == {device: maximum} and maximum >= 16
    initial = sum(plan[key][device] for key in ("resident_mib", "work_mib", "session_mib"))
    job = dict(id="context", task="next-token", trace=True, deadline_ms=60000,
               input=dict(input_ids=list(range(40, 650)), select_ids=[17, 18, 19]))

    def replay(conf):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "deploy.json"
            path.write_text(json.dumps(conf))
            out = subprocess.run([ROOT / "target/release/muxrt", "run", path], input=json.dumps(job)+"\n",
                                 text=True, capture_output=True, check=True, timeout=75)
            return json.loads(out.stdout)

    fixed = deepcopy(config)
    fixed["plans"][0].pop("cache_growth_mib")
    fixed["plans"][0]["resident_mib"][device] += maximum
    control = replay(fixed)["ok"]
    results = {}
    for extra in (8, 1, 0):
        config["devices"][device] = initial + extra
        result = replay(config)
        if extra == 0:
            assert "exceeds standalone device budget" in result["error"], result
            results["no_room_for_first_page"] = result["error"]
            continue
        assert result["ok"] == control, result
        ticks = result["trace"]
        assert ticks[0]["phase"] == "cache_wait" and ticks[0]["tokens"] == 0
        waits = [t["resources"]["requested_cache_mib"] for t in ticks if t["phase"] == "cache_wait"]
        final = ticks[-1]["resources"]["kv_pages"]
        assert sum(waits) == 8 and final["budget_bytes"] == sum(waits) * 1048576
        lifecycle = result["instance_lifecycle"][plan["id"]]
        trim = lifecycle.get("last_memory_trim")
        if extra == 1:
            assert trim and trim["report"]["removed_weight_bytes"] > 0 and trim["report"]["page_released_mib"] == 0
        else:
            assert trim is None
        results[f"headroom_{extra}_mib"] = dict(device_budget_mib=initial+extra, waits_mib=waits, final_pages=final,
                                                trim=trim, equal=True)
    return dict(device=device, initial_pool_mib=0, max_pool_mib=maximum, input_tokens=610,
                reference=control, runs=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    args.report.write_text(json.dumps(run(args.catalog), indent=2) + "\n")
