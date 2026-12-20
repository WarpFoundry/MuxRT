"""Compare actual grouped tensor launches with serial worker and scheduler results."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

from tests.harness import binaries
from tests.harness.service import ROOT


def catalog(exe, cuda):
    domain = "cuda:0" if cuda else "cpu:0"
    state = dict(kind="recurrent", dtype="bf16" if cuda else "f32", layers=1,
                 bytes_per_seq=16384, format="row")
    nodes = [dict(id="x", op="delta", reuse="dependencies"),
             dict(id="y", op="advance", inputs=["x"], reads=["s"], write="s")]
    loop = dict(nodes=nodes, next=["loop"], terminal=True)
    ir = dict(version=1, states=dict(s=dict(group=0, recovery="exact")),
              tasks=dict(run=dict(entry="loop", phases=dict(loop=loop))))
    plan = dict(model="rows", id="rows", plugin="native", tasks=["run"], compute=[domain],
                max_sessions=4, step_batch={"run": 4}, open_batch=["run"],
                options=dict(entry=str(exe)), execution_plan=ir, state_spec=dict(groups=[state]),
                resident_mib={domain: 4}, session_mib={domain: 1}, work_mib={})
    return dict(version=1, devices={domain: 1024}, plugins={"native": dict(program=str(exe))},
                plans=[plan])


def job(i, width, steps, **extra):
    return dict(id=str(i), model="rows", task="run", trace=True,
                input=dict(width=width, steps=steps, base=i+1, **extra))


def expected(j):
    x = j["input"]
    return dict(steps=x["steps"], sum=x["steps"] * sum(x["base"] + i % 5 for i in range(x["width"])))


def drive(command, messages):
    run = subprocess.run(command, input="".join(json.dumps(m)+"\n" for m in messages),
                         text=True, capture_output=True, timeout=45)
    assert run.returncode == 0, run.stderr
    return list(map(json.loads, run.stdout.splitlines())), run.stderr.splitlines()


def protocol(exe, plan):
    a, b, c, d = job(0, 9, 3), job(1, 259, 1), job(2, 512, 3), job(3, 63, 2)
    bad, rejected = job(4, 0, 2), job(5, 16, 2, reject=True)
    tasks = [a, b, bad, c]
    fault = [job(6, 17, 1, fault=True), job(7, 9, 1), job(8, 31, 1, group=0),
             job(9, 99, 1, group=0)]
    commands = [dict(op="load", plan=plan),
                dict(op="open_tick_batch", requests=tasks, budget_ms=10),
                dict(op="open", request=d), dict(op="open", request=rejected),
                dict(op="tick_batch", ids=["3", "2", "5", "0"]),
                dict(op="cancel", id="2"), dict(op="tick_batch", ids=["0", "3"]),
                dict(op="open_tick_batch", requests=fault),
                dict(op="open_tick_batch", requests=[job(1, 7, 1, solo=True), job(2, 12, 1)])]
    replies, log = drive([exe], commands)
    first = replies[1]["ok"]
    assert [r["id"] for r in first] == [r["id"] for r in tasks]
    assert first[0]["ok"]["batch_key"] == "loop" and "batch_key" not in first[1]["ok"]
    assert first[1]["ok"]["output"] == expected(b) and "invalid row width" in first[2]["error"]
    assert replies[4]["ok"][2]["error"] == "row rejected", replies
    assert [r["ok"]["output"] for r in replies[6]["ok"]] == [expected(a), expected(d)]
    isolated = replies[7]["ok"]
    assert all(r["error"] == "launch rejected" for r in isolated[:2])
    assert [r["ok"]["output"] for r in isolated[2:]] == list(map(expected, fault[2:]))
    assert [r["ok"]["output"] for r in replies[8]["ok"]] == list(map(expected, commands[8]["requests"]))
    assert [s for s in log if s.startswith("advance ")] == [
        "advance 3", "advance 4", "advance 2", "advance 2", "advance 1", "advance 1"], log
    assert log.count("init") == 11, log


def service(exe, config):
    path = exe.parent / "catalog.json"
    path.write_text(json.dumps(config))
    jobs = [job(i, 13 + i * 37, 5 + i % 4) for i in range(12)]
    replies, log = drive([binaries.muxrt(), "run", path], jobs)
    serial = json.loads(path.read_text())
    serial["plans"][0].pop("step_batch")
    serial["plans"][0].pop("open_batch")
    path.write_text(json.dumps(serial))
    baseline, trace = drive([binaries.muxrt(), "run", path], jobs)
    serial_rows = {r["id"]: r for r in baseline}
    rows = {r["id"]: r for r in replies}
    widths = []
    for j in jobs:
        row = rows[j["id"]]
        assert row.get("ok") == serial_rows[j["id"]]["ok"] == expected(j), row
        assert len(row["trace"]) == j["input"]["steps"]
        widths += [t["batch_width"] for t in row["trace"]]
    assert max(widths) > 1 and max(widths) <= 4, widths
    launches = [int(s.split()[1]) for s in log if s.startswith("advance ")]
    assert trace.count("advance 1") == len(widths), trace
    assert sum(launches) == len(widths) and max(launches) <= 4, log
    assert any(t["batch_width"] > 1 for row in rows.values() for t in row["trace"][1:]), widths
    assert len(launches) < len(widths) - len(jobs), launches
    print(f"{len(jobs)} jobs, {len(widths)} row steps, {len(launches)} launches, widths {sorted(set(launches))}")


def trial(cuda):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "batch"
        flags = ["nvcc", "-arch=native", "-x", "cu"] if cuda else ["c++", "-Wall", "-Wextra", "-Werror"]
        subprocess.run([*flags, "-std=c++17", "-I", ROOT / "src/platform/native/include",
                        "-I", ROOT / "src/plugins/devices/cuda/native/include",
                        ROOT / "tests/fixtures/execution_plan/batch.cpp", "-o", exe], check=True)
        config = catalog(exe, cuda)
        rows, log = drive([exe, "--peer-test"], [config["plans"][0]])
        assert [r["output"] for r in rows] == [expected(job(i, 5, 2)) for i in reversed(range(4))]
        assert [s for s in log if s.startswith("advance ")] == ["advance 2"]*4, log
        rows, log = drive([exe, "--joined-test"], [config["plans"][0]])
        assert [r["output"] for r in rows] == [expected(job(i, 5, 2)) for i in reversed(range(4))]
        assert [s for s in log if s.startswith("advance ")] == ["advance 4"]*2, log
        # Shared handle, but only the second step is in the same phase.
        rows, log = drive([exe, "--different-phase"], [config["plans"][0]])
        assert [r["output"] for r in rows] == [expected(job(i, 5, 2)) for i in reversed(range(4))]
        assert [s for s in log if s.startswith("advance ")] == ["advance 2", "advance 2", "advance 4"], log
        protocol(exe, config["plans"][0])
        service(exe, config)


if __name__ == "__main__":
    trial(os.environ.get("MUXRT_TEST_PLAN_CUDA") == "1")
