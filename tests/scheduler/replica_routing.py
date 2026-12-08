"""Force CUDA residency pressure with two compatible warm destinations, one on Intel NPU."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from tests.runtime.package_checkpoints import serve
from tests.integration.packaged_models import reference
from tests.scheduler.placement_cost import TARGET_DELAY
from tests.integration.service import ROOT, call
from tests.integration.service_relocation import wait_for


def trial(folder, catalog, binary, delays, calibrate, expect):
    folder.mkdir()
    source, local, npu, foreground = catalog["plans"]
    for target, delay in zip((local, npu), delays, strict=True):
        target["options"] = dict(target["options"], restore_delay_ms=delay)
    targets = {"local": local, "npu": npu}
    job = dict(
        model=source["model"],
        task="guided-latent",
        trace=True,
        input={"noise": [0.5, -0.25]},
    )
    graph_busy = (
        Path("/sys/bus/pci/devices")
        / npu["compute"][0].split(":", 1)[1]
        / "npu_busy_time_us"
    )
    rows = [[v / 8 for v in row] for row in [(2, -1, 1, 0, 3, -3), (-2, 3, 0, 1, 1, 2)]]
    expected = reference(rows, job["input"]["noise"])
    env = dict(os.environ, MUXRT_CACHE=str(folder / "cache"), MUXRT_POLICY="interactive")
    with serve(folder, catalog, env, binary=binary) as sock:
        wait_for(sock, source["id"], "ready")

        def open_session(ident, plan=None):
            req = dict(job, id=ident)
            if plan:
                req["plan"] = plan["id"]
            reply = call(sock, req)
            assert reply.get("partial") == {"completed_noise_steps": 1}, reply

        def finish(ident, target):
            row = call(
                sock,
                {
                    "append_input": ident,
                    "chunk": {"sequence": 0, "end": True, "data": {"offset": [0, 0]}},
                },
            )
            assert row.get("plan") == target["id"] and "ok" in row, row
            assert (
                max(
                    abs(a - b)
                    for a, b in zip(row["ok"]["latent"], expected, strict=True)
                )
                < 0.002
            )
            return row

        for name in calibrate:
            open_session("calibrate-" + name)
        open_session("mobile")
        for name, target in targets.items():
            open_session("pinned-" + name, target)
        owners = call(sock, {"resources": True})["owners"]
        assert all(
            any(r.get("request") == ident and r["plan"] == source["id"] for r in owners)
            for ident in ["mobile", *("calibrate-" + k for k in calibrate)]
        )
        for name in calibrate:
            ident, target = "calibrate-" + name, targets[name]
            transfer = call(
                sock, {"relocate": ident, "target": target["id"], "staging_mib": 1}
            )
            assert transfer.get("destination", {}).get("payload_bytes") == 10, transfer
            finish(ident, target)

        fg = call(
            sock,
            dict(
                job,
                id="foreground",
                model=foreground["model"],
                plan=foreground["id"],
                task="sample-latent",
                priority=10,
            ),
        )
        assert "ok" in fg, fg
        assert (
            max(abs(a - b) for a, b in zip(fg["ok"]["latent"], expected, strict=True))
            < 1e-6
        )
        after = call(sock, {"resources": True})["owners"]
        (owner,) = [
            r["plan"]
            for r in after
            if r["kind"] == "session" and r.get("request") == "mobile"
        ]
        if expect is not None:
            assert owner == targets[expect]["id"], after
        target = targets[owner]
        assert not any(
            r["kind"] == "resident" and r["plan"] == source["id"] for r in after
        )
        before = int(graph_busy.read_text())
        resumed = finish("mobile", target)
        busy = int(graph_busy.read_text()) - before
        steps = [row for row in resumed["trace"] if row["phase"] == "denoise"]
        assert [row["plan"] for row in steps] == [
            source["id"],
            target["id"],
            target["id"],
        ]
        assert [row["resources"]["noise_step"] for row in steps] == [0, 1, 2]
        devices = [row["compute"][0] for row in steps]
        assert devices == [
            source["compute"][0],
            target["compute"][0],
            target["compute"][0],
        ]
        if owner == "npu":
            assert busy > 0
        for name, other in targets.items():
            finish("pinned-" + name, other)
        assert not any(
            r["kind"] in ("session", "transfer", "host_checkpoint")
            for r in call(sock, {"resources": True})["owners"]
        )
        route = fg["instance_lifecycle"][source["id"]].get("last_replica_choice")
        if binary == ROOT / "target/release/muxrt":
            assert route["selected"] == target["id"] and route["default"] == local["id"]
            assert {
                name
                for name, t in targets.items()
                if route["group_transfer_ms"][t["id"]] is not None
            } == set(calibrate)
            if expect is None:
                times = route["group_transfer_ms"]
                # Keys are rounded to microseconds, then tied by the warm plan ranking.
                assert owner == min(
                    targets,
                    key=lambda k: (int(times[k] * 1000 + 0.5), targets[k]["step_ms"]),
                )
        return dict(
            selected=target["id"],
            restore_delay_ms=dict(zip(targets, delays)),
            route=route,
            foreground_dispatch_ms=fg["first_dispatch_ms"],
            step_devices=devices,
            npu_busy_delta_us_during_resume=busy,
            resumed_output=resumed["ok"],
            max_abs_error=max(
                abs(a - b)
                for a, b in zip(resumed["ok"]["latent"], expected, strict=True)
            ),
        )


def run(args):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package = root / "package"
        shutil.copytree(args.package, package)
        with (package / "muxrt_model.py").open("a") as stream:
            stream.write(TARGET_DELAY)
        config = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    ROOT / "products/muxrt/tools/catalog.py",
                    package,
                    "--python",
                    args.python,
                ]
            )
        )
        plans = {p["compute"][0].split(":")[0]: p for p in config["plans"]}
        gpu, npu = plans["cuda"], plans["npu"]
        (device,) = gpu["compute"]
        source = dict(gpu, id="source", step_ms=1)
        local = dict(gpu, id="local", step_ms=2, load_ms=5000)
        npu = dict(npu, id="npu", step_ms=30, load_ms=5000)
        fg = dict(gpu, id="foreground-plan", model="foreground-model")
        config.update(
            plans=[source, local, npu, fg],
            prewarm=["source"],
            pressure_migration=True,
            devices=config["devices"] | {device: 850},
        )
        both = ["local", "npu"]
        current = ROOT / "target/release/muxrt"
        out = {}
        if args.baseline:
            out["previous"] = trial(
                root / "old", config, args.baseline.resolve(), (600, 0), both, "local"
            )
        for label, delays, samples, expect in [
            ("unmodified_import", (0, 0), both, None),
            ("slow_local", (600, 0), both, "npu"),
            ("slow_npu", (0, 600), both, "local"),
            ("unknown_default", (600, 0), ["npu"], "local"),
        ]:
            out[label] = trial(root / label, config, current, delays, samples, expect)
        return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("package", "python", "output", "--baseline"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2) + "\n")
