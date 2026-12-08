"""Run package-defined DDIM tasks through native HTTP, a shared worker and the offline SDK."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from aiohttp.test_utils import TestClient, TestServer

from tests.harness.package_checkpoints import serve
from replays.integration.packaged_models import reference
from tests.harness.service import ROOT, call

sys.path.insert(0, str(ROOT / "src/products/muxrt/tools"))
from http_api import application


async def request(client, endpoint, body=None, status=200):
    url = "/muxrt/v1/" + endpoint
    response = (
        await client.get(url) if body is None else await client.post(url, json=body)
    )
    result = await response.json()
    assert response.status == status, (url, response.status, result)
    return result


async def trial(package, python):
    catalog = json.loads(
        subprocess.check_output(
            [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", package, "--python", python]
        )
    )
    plans = {p["compute"][0].split(":")[0]: p for p in catalog["plans"]}
    gpu, npu = plans["cuda"], plans["npu"]
    revision = gpu["options"]["revision"]
    assert npu["options"]["revision"] == revision
    noise = [0.5, -0.25]
    rows = [[v / 8 for v in row] for row in [(2, -1, 1, 0, 3, -3), (-2, 3, 0, 1, 1, 2)]]
    expected = reference(rows, noise)
    job = dict(
        model=gpu["model"],
        revision=revision,
        task="sample-latent",
        input={"noise": noise},
        trace=True,
    )
    busy = (
        Path("/sys/bus/pci/devices")
        / npu["compute"][0].split(":", 1)[1]
        / "npu_busy_time_us"
    )
    record = dict(revision=revision, reference=expected, outputs={})
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        env = dict(
            os.environ, MUXRT_CACHE=str(folder / "cache"), MUXRT_POLICY="round-robin"
        )
        with serve(folder, catalog, env) as sock:
            async with TestClient(
                TestServer(application(sock, enabled=["native"]))
            ) as client:
                inventory = await request(client, "models")
                assert job["task"] in inventory["models"][gpu["model"]]
                cold = await request(client, "instances")
                assert all(p["state"] == "unloaded" for p in cold["instances"].values())
                assert (await request(client, "observability")).keys() == call(
                    sock, {"observability": True}
                ).keys()

                # Warm only the source plan before opening an unpinned session.
                for kind in ("cuda", "npu"):
                    plan = plans[kind]
                    pinned = dict(job, plan=plan["id"])
                    http = await request(client, "infer", pinned)
                    direct = call(sock, dict(pinned, id="local"))["ok"]
                    sdk = json.loads(
                        subprocess.check_output(
                            [
                                ROOT / "target/release/examples/stream_input",
                                folder / "catalog.json",
                                plan["id"],
                            ],
                            input=json.dumps(dict(pinned, id="sdk")) + "\n",
                            env=env,
                            text=True,
                        )
                    )["ok"]
                    assert http["ok"] == direct == sdk, (http["ok"], direct, sdk)
                    assert (
                        sdk["device"].startswith(kind)
                        and http["trace"][0]["compute"] == plan["compute"]
                    )
                    err = max(
                        abs(a - b) for a, b in zip(sdk["latent"], expected, strict=True)
                    )
                    assert err < (1e-6 if kind == "cuda" else 0.002)
                    record["outputs"][kind] = dict(output=sdk, max_abs_error=err)
                    if kind == "cuda":
                        first = await request(
                            client,
                            "infer",
                            dict(job, id="guided", task="guided-latent"),
                        )
                        assert (
                            first.get("partial") == {"completed_noise_steps": 1}
                            and first["next_sequence"] == 0
                        )
                        owners = (await request(client, "resources"))["owners"]
                        assert any(
                            o.get("request") == "guided" and o["plan"] == gpu["id"]
                            for o in owners
                        )

                move = dict(id="guided", target=npu["id"], staging_mib=1)
                for invalid in (False, -1, 2**64):
                    error = await request(
                        client, "relocate", dict(move, staging_mib=invalid), 400
                    )
                    assert "staging_mib" in error["error"]
                refused = await request(
                    client, "relocate", dict(move, staging_mib=0), 400
                )
                assert (
                    "10 bytes" in refused["error"] and "allowance 0" in refused["error"]
                ), refused
                moved = await request(client, "relocate", move)
                assert (
                    moved["target"] == npu["id"]
                    and moved["snapshot"]["payload_bytes"] == 10
                )
                chunk = dict(sequence=0, end=True, data={"offset": [0, 0]})
                await request(
                    client,
                    "input",
                    dict(id="guided", chunk=dict(chunk, sequence=2)),
                    400,
                )
                before = int(busy.read_text())
                final = await request(client, "input", dict(id="guided", chunk=chunk))
                delta = int(busy.read_text()) - before
                devices = [
                    row["compute"][0]
                    for row in final["trace"]
                    if row["phase"] == "denoise"
                ]
                assert (
                    devices == [gpu["compute"][0], npu["compute"][0], npu["compute"][0]]
                    and delta > 0
                )
                assert final["ok"]["device"] == npu["compute"][0]
                err = max(
                    abs(a - b)
                    for a, b in zip(final["ok"]["latent"], expected, strict=True)
                )
                assert err < 0.002
                assert not any(
                    o.get("request")
                    for o in (await request(client, "resources"))["owners"]
                )
                record["continuation"] = dict(
                    step_devices=devices,
                    snapshot_bytes=moved["snapshot"]["payload_bytes"],
                    output=final["ok"],
                    max_abs_error=err,
                    npu_busy_delta_us=delta,
                )
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ["package", "python", "output"]:
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    args.output.write_text(
        json.dumps(asyncio.run(trial(args.package.resolve(), args.python)), indent=2)
        + "\n"
    )
