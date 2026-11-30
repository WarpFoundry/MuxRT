"""Reuse two NPU state buffers across branching schedules under shared-host contention."""

import argparse
import ast
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from tests.scheduler.device_headroom import catalog
from tests.runtime.package_checkpoints import serve
from tests.integration.service import ROOT, call


def replay(package):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model = root / "sampler"
        model.mkdir()
        spec = next(
            ast.literal_eval(node.value)
            for node in ast.parse((package / "muxrt_model.py").read_text()).body
            if isinstance(node, ast.Assign) and node.targets[0].id == "MUXRT_MODEL"
        )
        target = spec["targets"]["intel-npu"]
        for name in target["files"]:
            shutil.copyfile(package / name, model / name)
        shutil.copyfile(
            ROOT / "tests/fixtures/npu_denoiser/prefix_sampler.py", model / "sampler.py"
        )
        target["files"].append("sampler.py")
        target["resident_mib"]["cpu:0"] += 2
        spec.update(
            files=target["files"],
            entrypoint="sampler:load",
            tasks=["run-schedule"],
            targets={"intel-npu": target},
        )
        (model / "muxrt_model.json").write_text(json.dumps(spec))
        config = catalog(model)
        (plan,) = config["plans"]
        peer = dict(plan, id=plan["id"] + "-peer")
        config["plans"].append(peer)
        host = "cpu:0"
        config["devices"][host] = (
            2 * plan["resident_mib"][host]
            + plan["work_mib"][host]
            + plan["session_mib"][host]
            - 1
        )
        (queue,) = plan["compute"]
        counter = (
            Path("/sys/bus/pci/devices") / queue.split(":", 1)[1] / "npu_busy_time_us"
        )
        noise = [[0.5, -0.25], [-0.125, 0.375]]
        seed = ["0", "1", "2", "0"]
        branch = ["0", "1", "0", "2"]

        def job(ident, stages, scope, initial=noise, instance=plan):
            return {
                "id": ident,
                "plan": instance["id"],
                "task": "run-schedule",
                "trace": True,
                "input": {
                    "noise": initial,
                    "stages": stages,
                    "prefix_share_scope": scope,
                },
            }

        env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))
        path = root / "catalog.json"
        path.write_text(json.dumps(config))
        cases = [
            job("cold", branch, None),
            job("sdk-seed", seed, "trajectory"),
            job("sdk-branch", branch, "trajectory"),
            job("sdk-repeat", branch, "trajectory"),
        ]
        before = int(counter.read_text())
        raw = subprocess.check_output(
            [
                ROOT / "target/release/examples/stream_input",
                path,
                plan["id"],
                "--reuse",
            ],
            text=True,
            env=env,
            input="".join(json.dumps(case) + "\n" for case in cases),
        )
        sdk_busy = int(counter.read_text()) - before
        replies = [json.loads(line) for line in raw.splitlines()]
        sdk_steps = [len(row["trace"]) for row in replies]
        assert sdk_steps == [4, 4, 2, 1] and sdk_busy > 0
        assert replies[0]["ok"] == replies[2]["ok"] == replies[3]["ok"]
        with serve(root, config, env) as sock:

            def run(ident, stages, *, scope="trajectory", initial=noise, instance=plan):
                before = int(counter.read_text())
                row = call(sock, job(ident, stages, scope, initial, instance))
                assert "ok" in row, row
                ns = int(counter.read_text()) - before
                steps = row["trace"]
                assert ns > 0 and all(step["phase"] == "denoise" for step in steps)
                return {
                    "output": row["ok"],
                    "steps": len(steps),
                    "lookup": steps[0]["resources"]["prefix_lookup"],
                    "pool": steps[-1]["resources"]["resident_pool_bytes"][host],
                    "npu_busy_us": ns,
                }

            oracle = run("oracle", branch, scope=None)
            assert oracle["output"] == replies[0]["ok"]
            seeded = run("seed", seed)
            warm = run("branch", branch)
            exact = run("repeat", branch)
            other = run("other-domain", branch, scope="other")
            changed = run("changed-seed", branch, initial=list(reversed(noise)))
            assert (
                warm["output"] == exact["output"] == other["output"] == oracle["output"]
            )
            assert [
                x["steps"] for x in (oracle, seeded, warm, exact, other, changed)
            ] == [4, 4, 2, 1, 4, 4]
            for case, restored in [(warm, 2), (exact, 3)]:
                assert (
                    case["lookup"]["copied_bytes"] == 16
                    and case["lookup"]["restored_units"] == restored
                )
            assert changed["output"] == list(reversed(oracle["output"]))

            def life():
                return call(sock, {"instances": True})["instances"][plan["id"]][
                    "lifecycle"
                ]

            loaded = life()["last_load_ms"]
            isolated = run("another-instance", branch, instance=peer)
            assert isolated["steps"] == 4 and isolated["output"] == oracle["output"]
            revoke = life()["last_pool_revocation"]
            assert revoke["domain"] == host and revoke["revoked_mib"] == 1
            resumed = run("after-loan", branch)
            assert resumed["output"] == oracle["output"] and resumed["steps"] == 1
            assert (
                resumed["pool"]["quota"] == (1 << 20)
                and life()["last_load_ms"] == loaded
            )
            return {
                "plan": plan["id"],
                "physical_device": queue,
                "sdk": {
                    "steps": sdk_steps,
                    "npu_busy_us": sdk_busy,
                    "output": replies[2]["ok"],
                },
                "host_capacity_mib": config["devices"][host],
                "oracle": oracle,
                "seeded": seeded,
                "branch": warm,
                "exact": exact,
                "private": other,
                "changed_seed": changed,
                "other_instance": isolated,
                "revoked_mib": revoke["revoked_mib"],
                "after_loan": resumed,
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graphs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(replay(args.graphs), indent=2) + "\n")
