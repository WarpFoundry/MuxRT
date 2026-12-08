"""Exercise sampled NPU setup peaks independently of the installed driver."""

import sys
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

_REPO = Path(__file__).resolve().parents[2]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from plugins.devices.intel_npu import profiling


def graph(name):
    return {"blob": name, "sha256": name, "ports": {}}


def sample(spec, plan, worker):
    mib = profiling.MIB
    peak = 3 if spec["sha256"] == "base" else 5
    return {
        "queue": plan["compute"][0],
        "driver_version": 1,
        "graph_version": "1.5",
        "ports": spec["ports"],
        "npu_graph_storage": {"blob_bytes": 0, "port_bytes": mib},
        "context_ddr_bytes": {
            "ready": mib,
            "after_forward": mib,
            "graph_created": peak * mib,
        },
    }


class BudgetTests(TestCase):
    def plan(self, deferred):
        options = dict(graph("base"), batch_graphs={"2": graph("wide")})
        plan = {
            "options": options,
            "compute": ["npu:test"],
            "resident_mib": {"cpu:0": 1},
            "work_mib": {},
            "batch_work_mib": [{}, {}, {}],
        }
        if deferred:
            options["deferred_graph_bytes"] = profiling.MIB
            plan["batch_resident_mib"] = {"2": {"cpu:0": 7}}
        worker = {"program": "worker"}
        with patch.object(profiling, "measure", side_effect=sample):
            profiling.calibrate(plan, worker, worker, 0)
        return plan

    def test_deferred_width_uses_dispatch_workspace(self):
        p = self.plan(True)
        self.assertEqual(p["load_work_mib"], {"cpu:0": 2})
        self.assertEqual(p["batch_work_mib"], [{"cpu:0": n} for n in (0, 4, 4)])
        self.assertEqual(p["work_mib"], {"cpu:0": 4})
        self.assertEqual(p["resident_mib"], {"cpu:0": 1})
        self.assertEqual(p["batch_resident_mib"]["2"], {"cpu:0": 7})

    def test_eager_width_uses_load_workspace(self):
        p = self.plan(False)
        self.assertEqual(p["load_work_mib"], {"cpu:0": 4})
        self.assertEqual(p["resident_mib"], {"cpu:0": 2})
        self.assertEqual(p["work_mib"], {})


if __name__ == "__main__":
    main()
