"""Run one native plan through placement, activation, scheduling and cancellation."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

from tests.harness import binaries
from tests.harness.service import ROOT

SOURCE = ROOT / "tests/fixtures/execution_plan"


def catalog(exe, cuda):
    queue = "cuda:0" if cuda else "cpu:0"
    provider = "cuda-add" if cuda else "scalar-add"
    contract = dict(name="add", version=1)
    composition = dict(
        stages={"scan": {"combine": dict(provider=provider, requires=contract)}},
        providers={provider: dict(offers=contract, devices=[queue])},
    )
    ir = json.loads((SOURCE / "plan.json").read_text())
    nodes = ir["tasks"]["sum"]["phases"]["scan"]["nodes"]
    nodes.insert(0, dict(id="offset", op="bias", slot="combine", reuse="dependencies"))
    nodes.insert(2, dict(id="adjusted", op="shift", inputs=["item", "offset"]))
    nodes[-1]["inputs"] = ["adjusted"]
    state = dict(kind="recurrent", layers=1, dtype="f64", format="scalar", bytes_per_seq=8)
    plan = dict(id="arithmetic", model="example", plugin="native", tasks=list(ir["tasks"]),
                compute=[queue], resident_mib={queue: 1}, session_mib={queue: 1}, work_mib={},
                max_sessions=2, options=dict(entry=str(exe)), stage_composition=composition,
                state_spec=dict(groups=[state]), execution_plan=ir)
    return dict(version=1, devices={queue: 1024}, plugins={"native": dict(program=str(exe))},
                plans=[plan])


def jobs():
    return [dict(id="a", model="example", task="sum", input=dict(items=[2, 5, -1], left=5, right=-3), trace=True),
            dict(id="b", model="example", task="iterate", input=dict(items=[32], steps=3), trace=True)]


def exercise(exe, cuda):
    root = exe.parent
    config = catalog(exe, cuda)
    path = root / "catalog.json"
    path.write_text(json.dumps(config))
    def execute(command):
        run = subprocess.run(command, check=True, text=True,
                             input="".join(json.dumps(j) + "\n" for j in jobs()),
                             stdout=subprocess.PIPE, timeout=30,
                             env={**os.environ, "MUXRT_CACHE": str(root / "cache")})
        return list(map(json.loads, run.stdout.splitlines()))

    results = {r["id"]: r for r in execute([binaries.muxrt(), "run", path])}
    sdk = execute([binaries.example("stream_input"), path, "arithmetic", "--reuse"])
    assert execute([binaries.muxrt(), "stream", path, "--reuse"]) == sdk
    assert execute([binaries.muxrt(), "stream", path, "arithmetic"]) == [{"ok": sdk[0]["ok"]}]
    multiple = root / "multiple.json"
    multiple.write_text(json.dumps(dict(config, plans=config["plans"]+[dict(config["plans"][0], id="other")])))
    bad = subprocess.run([binaries.muxrt(), "stream", multiple], capture_output=True, timeout=30)
    assert bad.returncode and b"multiple plans" in bad.stderr, bad.stderr
    assert execute([binaries.muxrt(), "stream", multiple, "other", "--reuse"]) == sdk
    for direct, job in zip(sdk, jobs(), strict=True):
        shared = results[job["id"]]
        assert direct["ok"] == shared["ok"]
        for output in (direct, shared):
            for i, step in enumerate(output["trace"]):
                samples = (step.get("resources") or {}).get("operators", [])
                assert samples == ([] if step["phase"] == "refine" else [{"read_position": i}])
        assert [t["phase"] for t in direct["trace"]] == [t["phase"] for t in shared["trace"]]
    for key, value, phases in [("a", 12, ["scan"] * 3), ("b", 4, ["init"] + ["refine"] * 3)]:
        row = results[key]
        assert row.get("ok") == {"value": value}, row
        assert [t["phase"] for t in row["trace"]] == phases, row

    # The fixture rejects its first grouped command. Verify deployment
    # defaults in both clients, plus the CLI override and trace fallback.
    profile = catalog(exe, cuda)
    profile["direct_stream"] = dict(turns=4, cpu_placement="inherit")
    profile["plugins"]["native"]["args"] = ["--reject-once"]
    profiled = root/"profiled.json"
    profiled.write_text(json.dumps(profile))
    cli = [binaries.muxrt(), "stream", profiled, "--reuse"]
    for command in (cli, [binaries.example("stream_input"), profiled, "arithmetic", "--reuse"]):
        job = dict(jobs()[1], trace=False)
        failed = subprocess.run(command, text=True, input=json.dumps(job)+"\n",
                                capture_output=True, timeout=30)
        assert failed.returncode and not failed.stdout and "window rejected" in failed.stderr, failed
        assert execute(command) == sdk
    output = subprocess.check_output([*cli, "--turns", "1"], text=True,
                                     input=json.dumps(job)+"\n", timeout=30)
    assert json.loads(output) == {"ok": {"value": 4}}

    plan = config["plans"][0]
    plan["stage_bindings"] = {"scan": {"combine": "cuda-add" if cuda else "scalar-add"}}
    commands = [dict(op="load", plan=plan),
                *(dict(op="open_tick", request=j) for j in jobs()),
                dict(op="cancel", id="b"), dict(op="tick", id="b"),
                dict(op="tick", id="a"), dict(op="tick", id="a")]

    def send(messages, evaluations=0, flags=()):
        result = subprocess.run([exe, *flags], check=True, text=True, timeout=30, capture_output=True,
                                input="".join(json.dumps(m) + "\n" for m in messages))
        assert result.stderr.count("bias evaluation") == evaluations, result.stderr
        return list(map(json.loads, result.stdout.splitlines()))

    grouped = dict(op="stream_turns", id="b", limit=16)
    start = dict(op="open_tick", request=jobs()[1])
    rows = send([commands[0], start, grouped, dict(op="tick", id="b"), start, grouped],
                flags=["--reject-once"])
    assert rows[2].get("error") == "window rejected" and "ok" not in rows[2], rows
    assert rows[3].get("error") == "unknown session", rows
    assert len(rows[5]["ok"]) == 3 and rows[5]["ok"][-1]["output"] == {"value": 4}, rows
    telemetry = send([commands[0], commands[1], dict(grouped, id="a")], 1)
    assert len(telemetry[2]["ok"]) == 1 and "telemetry" in telemetry[2]["ok"][0], telemetry

    replies = send(commands, 1)
    assert replies[0]["ok"]["execution_plan"]["ir"] == plan["execution_plan"]
    assert replies[4].get("error") == "unknown session", replies
    assert replies[-1]["ok"]["output"] == {"value": 12}, replies
    del plan["execution_plan"]["tasks"]["sum"]["phases"]["scan"]["nodes"][0]["reuse"]
    assert send(commands, 3)[1:] == replies[1:]
    plan["stage_bindings"]["scan"]["combine"] = "missing"
    assert "unbound operator" in send(commands[:1])[0]["error"]


def tensor_entrypoints(exe, cuda):
    queue = "cuda:0" if cuda else "cpu:0"
    config = catalog(exe, cuda)
    config["plugins"]["native"]["args"] = ["--worker"]
    plan = config["plans"][0]
    plan.update(json.loads((SOURCE / "tensors.json").read_text()))
    plan.update(tasks=["run"], max_sessions=1)
    plan["state_spec"]["groups"][0]["dtype"] = "bf16" if cuda else "f32"
    contract = dict(name="double", version=1)
    plan["stage_composition"] = dict(
        stages={"compute": {"math": dict(provider="local", requires=contract)}},
        providers={"local": dict(offers=contract, devices=[queue])},
    )
    path = exe.parent / "tensor-catalog.json"
    path.write_text(json.dumps(config))
    job = dict(id="dynamic", model="example", task="run", trace=True,
               input=dict(widths=[4, 7, 512, 513]))
    for command in ([binaries.muxrt(), "run", path],
                    [binaries.muxrt(), "stream", path, "arithmetic", "--reuse"],
                    [binaries.example("stream_input"), path, "arithmetic", "--reuse"]):
        run = subprocess.run(command, check=True, text=True, input=json.dumps(job) + "\n",
                             stdout=subprocess.PIPE, timeout=30,
                             env={**os.environ, "MUXRT_CACHE": str(exe.parent / "cache")})
        row = json.loads(run.stdout)
        assert row.get("ok") == {"shape": [3, 513]}, row
        assert [step["phase"] for step in row["trace"]] == ["compute"] * 4, row


def trial(cuda=False):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "worker"
        include = ROOT / "src/platform/native/include"
        flags = ["c++", "-Wall", "-Wextra", "-Werror", "-std=c++17", "-I", include]
        if cuda:
            flags = ["nvcc", "-arch=native", "-std=c++17", "-x", "cu", "-I", include]
        else:
            test = Path(tmp) / "deferred"
            subprocess.run([*flags, SOURCE / "deferred.cpp", "-o", test], check=True)
            subprocess.run([test], check=True, timeout=30)
            test = Path(tmp) / "blocks"
            subprocess.run([*flags, SOURCE / "blocks.cpp", "-o", test], check=True)
            subprocess.run([test], check=True, timeout=30)
            test = Path(tmp) / "incremental"
            subprocess.run([*flags, SOURCE / "incremental.cpp", "-o", test], check=True)
            subprocess.run([test], check=True, timeout=30)
            test = Path(tmp) / "recurrent_input"
            subprocess.run([*flags, SOURCE / "recurrent_input.cpp", "-o", test], check=True)
            subprocess.run([test], check=True, timeout=30)
            test = Path(tmp) / "recovery"
            subprocess.run([*flags, SOURCE / "recovery.cpp", "-o", test], check=True)
            subprocess.run([test, SOURCE / "plan.json"], check=True)
        for fixture in ("buffers", "tensors", "profiles", "paged_rows"):
            test = Path(tmp) / fixture
            stream = ["--default-stream", "per-thread"] if cuda and fixture == "profiles" else []
            subprocess.run([*flags, *stream, "-I", ROOT / "src/plugins/devices/cuda/native/include",
                            SOURCE / f"{fixture}.cpp", "-o", test], check=True)
            if fixture == "tensors":
                subprocess.run([test, SOURCE / "tensors.json"], check=True, timeout=30)
                tensor_entrypoints(test, cuda)
            else:
                subprocess.run([test], check=True, timeout=30)
        subprocess.run([*flags, SOURCE / "worker.cpp", "-o", exe], check=True)
        exercise(exe, cuda)


if __name__ == "__main__":
    trial(os.environ.get("MUXRT_TEST_PLAN_CUDA") == "1")
