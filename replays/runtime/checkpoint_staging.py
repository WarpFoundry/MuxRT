"""Replay automatic admission with a compact opaque session on a memory-limited CUDA plan."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from tests.harness.package_checkpoints import feed, job, serve, to_second_boundary
from tests.harness.service import ROOT, call


def replay(base, folder, binary, mode, baseline):
    folder.mkdir()
    source = base["plans"][0]
    (gpu,) = source["compute"]
    foreground = dict(source, id="foreground", model="foreground")
    plans = [dict(source, id="source", step_ms=1, session_mib={gpu: 32}), foreground]
    if mode == "relocate":
        plans.append(dict(source, id="replica", step_ms=500))
    host = 1537 if mode == "relocate" else 770
    config = dict(
        base,
        plans=plans,
        prewarm=["source"],
        pressure_migration=True,
        devices=base["devices"]
        | {gpu: 900 if mode == "relocate" else 500, "cpu:0": host},
    )
    env = dict(os.environ, MUXRT_CACHE=str(folder / "cache"), MUXRT_POLICY="interactive")
    with serve(folder, config, env, binary=binary) as sock:
        to_second_boundary(sock, dict(job("reference"), plan="source"))
        reference = feed(sock, "reference", 1, [-0.125, 0.25])["ok"]
        to_second_boundary(sock, job("mobile"))
        if mode == "relocate":
            to_second_boundary(sock, dict(job("fixed"), plan="replica"))
        fg = call(
            sock,
            dict(
                job("urgent"),
                model="foreground",
                task="sample-latent",
                priority=10,
                deadline_ms=5000,
            ),
        )
        mobile = feed(sock, "mobile", 1, [-0.125, 0.25])
        assert mobile["ok"] == reference, mobile
        events = [
            e for e in mobile["trace"] if e["phase"] in ("park", "restore", "relocate")
        ]
        if baseline:
            assert "deadline" in str(fg.get("error", "")).lower() and not events, fg
        else:
            assert "ok" in fg and [e["phase"] for e in events] == (
                ["relocate"] if mode == "relocate" else ["park", "restore"]
            ), (fg, events)
            resources = events[0]["resources"]
            measured = resources.get(
                "serialized_bytes", resources.get("checkpoint_bytes")
            )
            estimate = next(
                e["resources"]["checkpoint_staging_bytes"]
                for e in reversed(mobile["trace"][: mobile["trace"].index(events[0])])
                if "checkpoint_staging_bytes" in (e.get("resources") or {})
            )
            assert 10 < measured == estimate < 1024, (measured, estimate)
        if mode == "relocate":
            assert feed(sock, "fixed", 1, [-0.125, 0.25])["ok"] == reference
        return {
            "host_budget_mib": host,
            "device_session_mib": 32,
            "admitted": "ok" in fg,
            "measured_bytes": None if baseline else measured,
            "reported_bound_bytes": None if baseline else estimate,
            "phases": [e["phase"] for e in events],
            "output": mobile["ok"],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    config = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                ROOT / "src/products/muxrt/tools/catalog.py",
                ROOT / "src/products/muxrt/examples/latent_denoiser",
                "--gpu-only",
                "--python",
                args.python.resolve(),
            ]
        )
    )
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ("relocate", "park"):
            for name, binary in [
                ("baseline", args.baseline),
                ("current", ROOT / "target/release/muxrt"),
            ]:
                if binary:
                    key = mode + "_" + name
                    result[key] = replay(
                        config,
                        Path(tmp) / key,
                        binary.resolve(),
                        mode,
                        name == "baseline",
                    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
