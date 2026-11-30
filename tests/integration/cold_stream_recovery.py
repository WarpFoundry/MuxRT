"""Retire a device via its health probe and restore a stream on a previously unloaded device."""

import argparse
import ast
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from tests.runtime.compute_health import wait_for
from tests.scheduler.device_headroom import catalog
from tests.runtime.package_checkpoints import job, serve
from tests.integration.service import ROOT, call
from tests.integration.service_stream_checkpoints import feed


def package_with_codec(directory, source):
    shutil.copytree(source, directory)
    entry = directory / "muxrt_model.py"
    source = entry.read_text()
    decl = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", "") == "MUXRT_MODEL"
    )
    spec = ast.literal_eval(decl.value)
    for target in spec["targets"].values():
        target["checkpoint_format"] = "ddim-xy-f32-v1"
    # In the negative control, the destination loads normally but advertises a different live codec.
    source += """
original_load = load_model
def load_model(context):
    model = original_load(context)
    if context["plan"]["options"].get("alternate_codec"):
        model.checkpoint_format = "incompatible"
    return model
"""
    entry.write_text(source)
    (directory / "muxrt_model.json").write_text(
        json.dumps(
            dict(
                spec,
                entrypoint="muxrt_model:load_model",
                files=["muxrt_model.py", *spec["files"]],
                targets={
                    k: dict(v, files=["muxrt_model.py", *v["files"]])
                    for k, v in spec["targets"].items()
                },
            )
        )
    )


def trial(folder, package, python, source_type, binary, *, old=False, mismatch=False):
    folder.mkdir()
    config = catalog(package, "--python", python)
    src, dst = sorted(
        config["plans"],
        key=lambda plan: not plan["compute"][0].startswith(source_type + ":"),
    )
    source, target = src["compute"][0], dst["compute"][0]
    assert (
        src["options"]["input_snapshot_codec"] == dst["options"]["input_snapshot_codec"]
    )
    dst["options"]["alternate_codec"] = mismatch
    probe = next(p for p in config["compute_probes"].values() if source in p["queues"])
    # The healthy path still executes the device provider's normal probe.
    original = probe["command"]
    marker = folder / "offline"
    wrapper = folder / "probe.py"
    wrapper.write_text("""import json, os, sys
from pathlib import Path
if Path(sys.argv[1]).exists():
    print(json.dumps({sys.argv[2]: {"ready": False, "reason": "test device offline"}}))
else:
    os.execvp(sys.argv[3], sys.argv[3:])
""")
    probe["command"] = {
        "program": sys.executable,
        "args": [
            str(wrapper),
            str(marker),
            source,
            original["program"],
            *original.get("args", []),
        ],
        "env": original.get("env", {}),
    }
    env = os.environ | {"MUXRT_CACHE": str(folder / "cache")}
    with serve(folder, config, env, binary=binary) as sock:

        def resources():
            return call(sock, {"resources": True})

        def run_control(ident, plan):
            assert call(sock, dict(job(ident), plan=plan["id"]))["next_sequence"] == 0
            feed(sock, ident, 0)
            return feed(sock, ident, 1)["ok"]["latent"]

        reference = run_control("source-ref", src)
        for ident, pins in (("flexible", {}), ("fixed", {"devices": [source]})):
            reply = call(sock, dict(job(ident), stream_checkpoint_bytes=4096, **pins))
            assert reply["checkpoint"]["saved"], reply
            assert feed(sock, ident, 0)["checkpoint"]["saved"]
        assert all(o["plan"] != dst["id"] for o in resources()["owners"])
        assert (
            call(sock, {"instances": True})["instances"][dst["id"]].get("last_load_ms")
            is None
        )
        marker.touch()
        wait_for(
            resources,
            lambda r: (
                r["compute_devices"][source]["probe_state"] == "unavailable"
                and not any(o["plan"] == src["id"] for o in r["owners"])
            ),
        )
        fixed = feed(sock, "fixed", 1)
        assert (
            fixed["error_kind"] == "worker_failure"
            and fixed["last_boundary_next_sequence"] == 1
        ), fixed
        before = resources()["owners"]
        outcome = feed(sock, "flexible", 1)
        assert not any(o.get("request") for o in resources()["owners"])
        if old or mismatch:
            assert (
                outcome["error_kind"] == "worker_failure"
                and outcome["last_boundary_next_sequence"] == 1
            ), outcome
            if mismatch:
                assert (
                    "incompatible" in outcome["error"]
                    and outcome["unconfirmed_input_sequence"] == 1
                ), outcome
                run_control("healthy", dst)
            return {
                "source": source,
                "target": target,
                "error": outcome,
                "pinned_error": fixed,
            }
        assert any(
            o["kind"] == "host_checkpoint" and o["request"] == "flexible"
            for o in before
        )
        assert not any(
            o["kind"] == "resident" and o["plan"] == dst["id"] for o in before
        )
        assert outcome["plan"] == dst["id"], outcome
        phases = [row["phase"] for row in outcome["trace"]]
        assert phases.count("restore") == phases.count("stream_recovery") == 1
        expected = run_control("target-ref", dst)
        result = outcome["ok"]["latent"]
        errors = [
            max(abs(a - b) for a, b in zip(result, ref, strict=True))
            for ref in (reference, expected)
        ]
        assert max(errors) < 0.002
        return {
            "source": source,
            "target": target,
            "destination_cold_before_append": True,
            "output": result,
            "max_abs_vs_source": errors[0],
            "max_abs_vs_target": errors[1],
            "phases": phases,
            "pinned_error": fixed,
            "remaining_request_owners": 0,
        }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("package", "python", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--baseline", type=Path)
    args = cli.parse_args()
    report = {}
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        package = root / "package"
        package_with_codec(package, args.package)
        binary = ROOT / "target/release/muxrt"
        if args.baseline:
            report["before"] = trial(
                root / "before",
                package,
                args.python,
                "npu",
                args.baseline.resolve(),
                old=True,
            )
        for key in ("npu", "cuda"):
            report[key] = trial(root / key, package, args.python, key, binary)
        report["mismatch"] = trial(
            root / "mismatch", package, args.python, "cuda", binary, mismatch=True
        )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
