"""Resolve packaged worker entry points per profile without running model code."""

from pathlib import Path
import json
import subprocess
import sys
import tempfile

from tests.integration.service import ROOT


def trial():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        target = {"resident_mib": {}, "work_mib": {}, "session_mib": {}}
        spec = {
            "abi": 1,
            "model": "external",
            "tasks": ["score"],
            "entrypoint": "model:load",
            "files": ["model.py", "program"],
            "targets": {
                "linux-host": [
                    dict(target, profile="python"),
                    dict(target, profile="native", native_worker="program", worker_timeout_ms=850, fetch_ms=35),
                    dict(target, profile="bad-timeout", worker_timeout_ms=0),
                    dict(
                        target,
                        profile="missing",
                        files=["model.py"],
                        native_worker="program",
                    ),
                    dict(
                        target,
                        profile="unbound",
                        native_worker="program",
                        provider_options={},
                    ),
                ]
            },
        }
        (root / "muxrt_model.json").write_text(json.dumps(spec))
        (root / "model.py").write_text(
            "raise AssertionError('imported during discovery')"
        )
        (root / "program").write_bytes(b"test-only compiled artifact")

        def catalog():
            return json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        ROOT / "products/muxrt/tools/catalog.py",
                        root,
                        "--device",
                        "cpu:0",
                    ]
                )
            )

        result = catalog()
        plans = {p["profile"]: p for p in result["plans"]}
        assert set(plans) == {"python", "native"}, result
        native = plans["native"]
        assert native["fetch_ms"] == 35 and "fetch_ms" not in plans["python"]
        assert native["options"]["worker_timeout_ms"] == 850
        assert "worker_timeout_ms" not in plans["python"]["options"]
        assert native["options"]["revision"] == plans["python"]["options"]["revision"]
        assert native["release"]["program"]["executable"]
        assert not plans["python"]["release"]["program"].get("executable")
        assert result["plugins"][native["plugin"]]["program"] == "@release/program"
        errors = result["device_probe_errors"]
        assert "worker_timeout_ms" in errors[f"cpu:0@profile=bad-timeout/{root.name}"]
        assert "target files" in errors[f"cpu:0@profile=missing/{root.name}"]
        assert "does not implement bind_package" in errors[f"cpu:0@profile=unbound/{root.name}"]
        (root / "program").write_bytes(b"different compiled artifact")
        updated = catalog()["plans"]
        assert all(
            p["options"]["revision"] != native["options"]["revision"] for p in updated
        )


if __name__ == "__main__":
    trial()
