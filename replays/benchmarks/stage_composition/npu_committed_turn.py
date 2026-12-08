"""Check that a shared turn provider preserves native graph telemetry and input boundaries."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from replays.benchmarks.stage_composition.dual_denoiser import stage
from replays.integration.packaged_models import reference
from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import job, measured_service


def trial(compiled, directory):
    package = directory / "denoiser"
    stage(compiled, package, bounded_turn=True)
    deployment = directory / "deployment.json"
    deployment.write_text(json.dumps({"models": [dict(path=str(package), device="npu", prewarm=False)]}))
    cfg = json.loads(subprocess.check_output([
        sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", "--deployment", deployment, "--disable-device-plugin", "cuda",
    ]))
    plan, = cfg["plans"]
    device, = plan["compute"]
    assert device.startswith("npu:") and plan["fixed_memory"]
    busy = Path("/sys/bus/pci/devices") / device.split(":", 1)[1] / "npu_busy_time_us"
    env = dict(os.environ, MUXRT_CACHE=str(directory / "cache"))
    catalog = directory / "catalog.json"
    catalog.write_text(json.dumps(cfg))
    request = dict(job("plain"), plan=plan["id"], task="sample-latent")
    expected = reference([[v / 8 for v in row] for row in [(2, -1, 1, 0, 3, -3), (-2, 3, 0, 1, 1, 2)]],
                         request["input"]["noise"])
    before = int(busy.read_text())
    raw = subprocess.check_output([ROOT / "target/release/examples/stream_input", catalog, plan["id"], "--reuse"],
                                  input=json.dumps(request) + "\n", text=True, env=env)
    sdk = json.loads(raw)
    sdk_busy = int(busy.read_text()) - before
    with measured_service(directory, cfg, env) as (sock, digest):
        before = int(busy.read_text())
        solo = call(sock, request)
        service_busy = int(busy.read_text()) - before
        assert sdk_busy > 0 and service_busy > 0
        assert solo["ok"] == sdk["ok"] and sdk["ok"]["device"] == device
        assert max(abs(a-b) for a, b in zip(sdk["ok"]["latent"], expected, strict=True)) < 0.002
        for result in (sdk, solo):
            assert [r["resources"]["noise_step"] for r in result["trace"]] == [0, 1, 2]
        held = call(sock, dict(job("guided"), plan=plan["id"]))
        assert held["partial"] == {"completed_noise_steps": 1}
        resumed = call(sock, dict(append_input="guided", chunk=dict(sequence=0, data={"offset": [0, 0]}, end=True)))
        assert resumed["ok"] == solo["ok"]
        instance = call(sock, {"instances": True})["instances"][plan["id"]]
        report = instance["load_report"]
        assert report["stage_bindings"]["denoise"]["turn"] == "muxrt.committed-turn"
        return dict(controller_sha256=digest, plan=plan["id"], bindings=report["stage_bindings"],
                    fixed=report["fixed_memory"], sdk=sdk, service=solo, partial=held["partial"],
                    resumed=resumed["ok"], reference=expected, sdk_busy_us=sdk_busy, service_busy_us=service_busy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiled", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        record = trial(args.compiled, Path(tmp))
    args.output.write_text(json.dumps(record, indent=2) + "\n")
