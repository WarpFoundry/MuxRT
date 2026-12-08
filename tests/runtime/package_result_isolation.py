"""Overflow one real GPU sampler while another stream and other batch members continue."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from aiohttp.test_utils import TestClient, TestServer

from tests.scheduler.device_headroom import catalog
from tests.plugins.http_model_package import application, request
from tests.runtime.package_checkpoints import job, serve
from tests.integration.service import ROOT


async def replay(python, folder, *, numeric_encoder=False):
    package = ROOT / "products/muxrt/examples/latent_denoiser"
    if numeric_encoder:
        from runtime.planning.release import definition

        package = Path(shutil.copytree(package, folder / "release"))
        spec = definition((package / "muxrt_model.py").read_bytes())
        spec["files"].append("muxrt_model.py")
        spec["entrypoint"] = "muxrt_model:load_model"
        spec["targets"]["cuda"]["result_encoder"] = "plugins.common.transport.numeric_json:encode"
        (package / "muxrt_model.json").write_text(json.dumps(spec))
    config = catalog(package, "--python", python)
    plan, = config["plans"]
    logs = folder / "logs"
    env = os.environ | dict(MUXRT_CACHE=str(folder / "cache"), MUXRT_LOG_DIR=str(logs),
                            MUXRT_POLICY="round-robin")
    sample = dict(job("control"), task="sample-latent")
    bad = dict(sample, id="overflow", input={"noise": [3e38, -3e38]})
    with serve(folder, config, env) as sock:
        async with TestClient(TestServer(application(sock, enabled=["native"]))) as client:
            control = (await request(client, "infer", sample))["ok"]
            held = await request(client, "infer", job("held"))
            assert held["partial"] == {"completed_noise_steps": 1}
            failure = await request(client, "infer", bad, 500)
            assert failure["error_kind"] == "model_output_error", failure
            chunk = dict(sequence=0, end=True, data={"offset": [0, 0]})
            resumed = await request(client, "input", dict(id="held", chunk=chunk))
            assert resumed["ok"] == control
            assert (await request(client, "infer", dict(sample, id=bad["id"])))["ok"] == control
            owners = (await request(client, "resources"))["owners"]
            assert not any(owner.get("request") for owner in owners)
    path = folder / "catalog.json"
    jobs = [dict(sample, id="a"), bad, dict(sample, id="b"), dict(sample, id="c")]
    batch_logs = folder / "batch-logs"
    raw = subprocess.check_output([ROOT / "target/release/muxrt", "run", path],
                                  input="".join(json.dumps(j) + "\n" for j in jobs),
                                  env=env | {"MUXRT_LOG_DIR": str(batch_logs)}, text=True, timeout=120)
    replies = {row["id"]: row for row in map(json.loads, raw.splitlines())}
    assert replies["overflow"]["error_kind"] == "model_output_error"
    assert all(replies[key]["ok"] == control for key in ("a", "b", "c"))

    def commands(directory):
        return [event["fields"] for file in directory.glob("*.jsonl")
                for line in file.read_text().splitlines() if (event := json.loads(line))["event"] == "worker_command"]

    processes = {entry["worker_pid"] for entry in commands(logs)}
    assert len(processes) == 1
    mixed, = [entry["request_ids"] for entry in commands(batch_logs)
              if entry["op"] == "tick_batch" and entry["status"] == "member_rejected"]
    assert "overflow" in mixed and len(mixed) > 1, mixed
    sdk = subprocess.run([ROOT / "target/release/examples/stream_input", path, plan["id"]],
                         input=json.dumps(bad) + "\n", capture_output=True, text=True, env=env, timeout=120)
    assert sdk.returncode and "cannot be encoded as JSON" in sdk.stderr, sdk
    return dict(model=plan["model"], device=plan["compute"][0], input=bad["input"],
                http_status=500, failure=failure["error_kind"], diagnostic=failure["error"],
                same_service_worker=True, resumed=resumed["ok"], independent=control,
                mixed_batch_ids=mixed, healthy_batch_outputs_match=3, retry_same_id=True,
                sdk_reported_output_error=True, session_owners_after_completion=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--numeric-encoder", action="store_true",
                        help="run the managed worker with the optional native JSON result encoder")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = asyncio.run(replay(args.python.resolve(), Path(tmp), numeric_encoder=args.numeric_encoder))
    if args.numeric_encoder:
        result["frame_encoder"] = "plugins.common.transport.numeric_json:encode"
    args.report.write_text(json.dumps(result, indent=2) + "\n")
