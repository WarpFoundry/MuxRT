"""Compile a native model without accelerator dependencies and exercise its row ownership over ABI 1."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from tests.harness.service import ROOT


def trial(include):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "counter"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                ROOT / "src/platform/native/include",
                "-I",
                include,
                ROOT / "tests/fixtures/native_batch/counter.cpp",
                "-o",
                exe,
            ],
            check=True,
        )
        with subprocess.Popen(
            [exe], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as worker:

            def cmd(op, **fields):
                worker.stdin.write(json.dumps(dict(op=op, **fields)) + "\n")
                worker.stdin.flush()
                return json.loads(worker.stdout.readline())

            def start(k, n):
                assert cmd("open", request=dict(id=k, task="count", input=n)) == {
                    "ok": None
                }

            try:
                hello = cmd("hello")["ok"]
                assert hello["abi"] == 1 and hello["step_budget"] is True
                assert "ok" in cmd(
                    "load",
                    plan={
                        "options": {"entry": "/unused"},
                        "batch": {"double": 8},
                        "step_batch": {"count": 4},
                    },
                )
                assert hello["batch_budget"] is True
                start("x", 2)
                assert "already loaded" in cmd("load", plan={"options": {"entry": "/unused"}})["error"]
                start("y", 3)
                limited = cmd("tick_batch", ids=["x", "y"], budget_ms=2.5)["ok"]
                assert [row["ok"]["telemetry"]["batch_ms"] for row in limited] == [2.5, 2.5]
                start("budgeted", 10)
                grant = cmd("tick", id="budgeted", budget_ms=2.5)["ok"]
                assert grant["output"] == 11 and grant["telemetry"]["granted_ms"] == 2.5
                rows = cmd(
                    "batch",
                    requests=[
                        dict(id=str(i), task="double", input=x)
                        for i, x in enumerate([8, 0, -1, 5])
                    ],
                )["ok"]
                assert [r["id"] for r in rows] == ["0", "1", "2", "3"]
                assert [rows[i]["ok"]["output"] for i in (0, 3)] == [16, 10]
                assert (
                    rows[1]["error"] == "bad value" and "terminal" in rows[2]["error"]
                )
                for k, n in [("waiting", 1), ("bad", 0), ("done", 4), ("peer", 20)]:
                    start(k, n)
                mixed = cmd("tick_batch", ids=["bad", "waiting", "done"])
                assert (
                    mixed["batch_report"]["resident_pool_bytes"]["cpu:0"]["allocated"]
                    == 8
                )
                rows = mixed["ok"]
                assert [r["id"] for r in rows] == ["bad", "waiting", "done"]
                assert (
                    rows[0]["error"] == "row failed"
                    and rows[1]["ok"]["input_boundary"]["update"] == 1
                    and rows[2]["ok"]["output"] == 5
                )
                for name in ["bad", "done"]:
                    assert "unknown session" in cmd("tick", id=name)["error"]
                assert (
                    "waiting for input"
                    in cmd("tick_batch", ids=["waiting", "peer"])["error"]
                )
                assert cmd(
                    "input", id="waiting", chunk=dict(sequence=0, data=2, end=True)
                ) == {"ok": None}
                assert cmd("tick", id="waiting")["ok"]["output"] == 4
                for flag, error in [
                    (-1, "group failed"),
                    (-2, "incorrect number of batch results"),
                ]:
                    start("a", 2)
                    start("b", flag)
                    failed = cmd("tick_batch", ids=["a", "b"])
                    assert (
                        failed["batch_report"]["resident_pool_bytes"]["cpu:0"][
                            "allocated"
                        ]
                        == 4
                    )
                    rows = failed["ok"]
                    assert rows == [{"id": i, "error": error} for i in ["a", "b"]]
                    for name in ["a", "b"]:
                        assert "unknown session" in cmd("tick", id=name)["error"]
                assert cmd("tick", id="peer")["ok"]["output"] == 21
            finally:
                cmd("unload")
                worker.stdin.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json-include", type=Path, default=Path("/usr/include"))
    trial(p.parse_args().json_include)
