"""Admit, reuse and reclaim an NPU batch graph while the base model remains loaded."""

import argparse
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

from tests.plugins.intel_npu import tensor
from tests.plugins.npu_batch import package
from tests.runtime.package_checkpoints import serve
from tests.integration.service import call


def trial(root, fixture, pair):
    folder = root / "model"
    folder.mkdir()
    domain = "cpu:0"
    grant = {domain: 1}
    catalog = package(folder, fixture, pair, batch_resident_mib="auto")
    (primary,) = catalog["plans"]
    assert primary["batch_resident_mib"] == {"2": grant}
    primary.update(
        resident_mib={domain: 2},
        work_mib={domain: 2},
        load_work_mib={domain: 1},
        batch_work_mib=[{domain: 1}, {domain: 2}],
    )
    other = deepcopy(primary)
    other.update(
        id=primary["id"] + "-peer",
        model="peer",
        work_mib={domain: 3},
        load_work_mib={domain: 3},
        batch_work_mib=[{domain: 3}, {domain: 3}],
    )
    catalog["plans"].append(other)
    dataset = fixture / "test_data_set_0"
    image = tensor(dataset / "input_0.pb")
    ((output, expected),) = tensor(dataset / "output_0.pb").items()
    env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))

    def request(sock, plan, idx):
        return call(
            sock,
            {
                "plan": plan["id"],
                "task": plan["tasks"][0],
                "id": str(idx),
                "input": {"tensors": image},
                "trace": True,
            },
        )

    def burst(sock, *, broken=False):
        with ThreadPoolExecutor(16) as clients:
            rows = list(clients.map(lambda i: request(sock, primary, i), range(24)))
        turns = {}
        failures = 0
        for row in rows:
            if broken and "error" in row:
                assert "digest mismatch" in row["error"], row
                failures += 1
                continue
            values = row["ok"]["tensors"][output]["values"]
            assert len(values) == len(expected["values"])
            assert all(
                abs(x - y) <= 0.1 + 0.02 * abs(y)
                for x, y in zip(values, expected["values"])
            )
            (tick,) = row["trace"]
            turns[tick["dispatch_us"]] = tick
        return list(turns.values()), failures

    def charge(sock, plan):
        owners = call(sock, {"resources": True})["owners"]
        return next(
            r["reserved_mib"][domain]
            for r in owners
            if r["kind"] == "resident" and r["plan"] == plan["id"]
        )

    def once(ticks):
        wide = [t for t in ticks if t["batch_width"] == 2]
        grants = [t for t in wide if t["execution_tier"]["resident_grant_mib"]]
        assert len(grants) == 1 and len(wide) > 1, ticks
        assert grants[0]["execution_tier"]["resident_grant_mib"] == grant
        assert all(
            t["resources"]["graph_prepared_this_turn"]
            == bool(t["execution_tier"]["resident_grant_mib"])
            for t in wide
        )
        return {
            "wide_dispatches": len(wide),
            "grants": len(grants),
            "host_bytes_after_prepare": grants[0]["resources"]["resident_pool_bytes"][
                domain
            ]["allocated"],
        }

    catalog["devices"][domain] = 4
    with serve(root, catalog, env) as sock:
        ticks, _ = burst(sock)
        assert all(t["batch_width"] == 1 for t in ticks) and charge(sock, primary) == 2
        assert any(t["execution_tier"]["blocked_by_memory"] for t in ticks)
    catalog["devices"][domain] = 7
    with serve(root, catalog, env) as sock:
        first = once(burst(sock)[0])
        assert charge(sock, primary) == 3
        state = lambda: call(sock, {"instances": True})["instances"][primary["id"]][
            "lifecycle"
        ]
        load = state()["last_load_ms"]
        assert "ok" in request(sock, other, "other")
        receipt = state()["last_memory_trim"]
        assert (
            receipt["report"]["released_batch_widths"] == [2]
            and charge(sock, primary) == 2
        )
        second = once(burst(sock)[0])
        assert charge(sock, primary) == 3 and charge(sock, other) == 2
        assert load == state()["last_load_ms"]
    primary["options"]["batch_graphs"]["2"]["sha256"] = "0" * 64
    with serve(root, catalog, env) as sock:
        _, failures = burst(sock, broken=True)
        assert (
            failures
            and charge(sock, primary) == 2
            and "ok" in request(sock, primary, "base")
        )
    return {
        "queue": primary["compute"][0],
        "graph_sha256": other["options"]["batch_graphs"]["2"]["sha256"],
        "base_resident_mib": 2,
        "narrow_only_domain_mib": 4,
        "two_model_domain_mib": 7,
        "first": first,
        "trim": receipt,
        "after_regrant": second,
        "wide_load_failed_rows": failures,
        "after_failed_prepare_mib": 2,
        "base_remained_loaded": True,
        "all_successful_outputs_match_reference": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("fixture", "pair", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = trial(Path(tmp), args.fixture, args.pair)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
