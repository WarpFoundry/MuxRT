"""Run the same DDIM revision on GPU and NPU and move live sessions between them."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Barrier

from tests.runtime.package_checkpoints import serve
from tests.integration.packaged_models import reference
from tests.integration.service import ROOT, call
from tests.integration.service_relocation import wait_for


def run(package, python, *, check_workspace=False):
    config = json.loads(
        subprocess.check_output(
            # This relocation regression measures per-step workspace reservations on both queues.
            [sys.executable, ROOT / "products/muxrt/tools/catalog.py", package, "--python", python, "--legacy-elastic"]
        )
    )
    plans = {p["compute"][0].split(":")[0]: p for p in config["plans"]}
    assert set(plans) == {"cuda", "npu"}, config.get("device_probe_errors")
    gpu, npu = plans["cuda"], plans["npu"]
    assert gpu["options"]["revision"] == npu["options"]["revision"]
    assert "input_equals" not in npu  # Raw graph ports are private to the package.
    busy = (
        Path("/sys/bus/pci/devices")
        / npu["compute"][0].split(":", 1)[1]
        / "npu_busy_time_us"
    )
    noise = [0.5, -0.25]
    rows = [[v / 8 for v in r] for r in [(2, -1, 1, 0, 3, -3), (-2, 3, 0, 1, 1, 2)]]
    expected = reference(rows, noise)
    job = dict(
        id="sample",
        task="sample-latent",
        model=npu["model"],
        trace=True,
        input={"noise": noise},
    )

    def check(output, kind):
        assert output["device"].startswith(kind), output
        error = max(abs(a - b) for a, b in zip(output["latent"], expected, strict=True))
        assert error < (1e-6 if kind == "cuda" else 0.002), (expected, output)
        return error

    record = dict(
        revision=npu["options"]["revision"], reference=expected, sdk={}, transfer={}
    )
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        env = dict(
            os.environ, MUXRT_CACHE=str(folder / "cache"), MUXRT_POLICY="round-robin"
        )
        catalog = folder / "catalog.json"
        catalog.write_text(json.dumps(config))
        for kind, plan in plans.items():
            before = int(busy.read_text())
            raw = subprocess.check_output(
                [ROOT / "target/release/examples/stream_input", catalog, plan["id"]],
                input=json.dumps(job) + "\n",
                text=True,
                env=env,
            )
            out = json.loads(raw)["ok"]
            error = check(out, kind)
            record["sdk"][kind] = dict(output=out, max_abs_error=error)
            if kind == "npu":
                delta = int(busy.read_text()) - before
                assert delta > 0
                record["sdk"][kind]["busy_delta_us"] = delta

        if check_workspace:
            request = folder / "sdk-job.json"
            request.write_text(json.dumps(job))
            transfer = json.loads(subprocess.check_output([
                ROOT / "target/release/examples/relocate", catalog, npu["id"], npu["id"], request,
            ], env=env))
            assert transfer["equal"] and transfer["transfer"]["destination"]["next_work_mib"] == {"cpu:0": 1}
            record["npu_replica_restore"] = transfer

        tight = dict(npu, resident_mib={"cpu:0": 0})
        catalog.write_text(json.dumps(dict(config, plans=[tight])))
        refused = subprocess.run(
            [ROOT / "target/release/examples/stream_input", catalog, tight["id"]],
            input=json.dumps(job) + "\n",
            text=True,
            env=env,
            capture_output=True,
        )
        assert (
            refused.returncode and "resident host bytes, budget 0" in refused.stderr
        ), refused.stderr
        record["underfunded_graphs_rejected"] = True
        for src, dst in [("npu", "cuda"), ("cuda", "npu")]:
            source, target = plans[src], plans[dst]
            with serve(folder, dict(config, prewarm=[source["id"]]), env) as sock:
                wait_for(sock, source["id"], "ready")
                held = call(sock, dict(job, id="held", task="guided-latent"))
                assert held.get("partial") == {"completed_noise_steps": 1}, held
                if source.get("stage_composition"):
                    selected = call(sock, {"models": True})["plans"][source["id"]]["stage_bindings"]
                    active = call(sock, {"instances": True})["instances"][source["id"]]["load_report"]["stage_bindings"]
                    assert active == selected and active
                    record.setdefault("stage_bindings", {})[src] = active
                if src == "npu":
                    load = call(sock, {"instances": True})["instances"][source["id"]][
                        "load_report"
                    ]
                    storage = load["npu_graph_storage"]
                    assert storage["port_bytes"] == 3 * 2 * 2 * 4
                    assert storage["blob_bytes"] == sum(
                        p.stat().st_size for p in package.glob("*.blob")
                    )
                    record["npu_graph_storage"] = storage
                    cases = []
                    # Interleave independent sessions with the paused denoiser in the same worker.
                    for index, initial in enumerate(
                        [[0, 0], [-0.25, 0.5], [0.75, 0.125]]
                    ):
                        result = call(
                            sock,
                            dict(
                                job,
                                id=f"session-{index}",
                                plan=source["id"],
                                input={"noise": initial},
                            ),
                        )
                        wanted = reference(rows, initial)
                        error = max(
                            abs(a - b)
                            for a, b in zip(result["ok"]["latent"], wanted, strict=True)
                        )
                        assert error < 0.002 and len(result["trace"]) == 3
                        cases.append(dict(noise=initial, max_abs_error=error))
                    record["interleaved_npu_sessions"] = cases
                owners = call(sock, {"resources": True})["owners"]
                assert any(
                    r.get("request") == "held" and r["plan"] == source["id"]
                    for r in owners
                ), owners
                # While the new GPU worker is loading and doing its first forward, the
                # already-resident NPU can serve another complete inference independently.
                if src == "npu":
                    with ThreadPoolExecutor(1) as clients:
                        warming = clients.submit(
                            call, sock, dict(job, id="warm", plan=target["id"])
                        )
                        wait_for(sock, target["id"], "starting")
                        peer = call(sock, dict(job, id="peer", plan=source["id"]))
                        warm = warming.result()
                    check(peer["ok"], src)
                    check(warm["ok"], dst)
                    cuda = warm["trace"][0]
                    first, last = peer["trace"][0], peer["trace"][-1]
                    overlap = min(last["finish_us"], cuda["finish_us"]) - max(
                        first["dispatch_us"], cuda["dispatch_us"]
                    )
                    assert overlap > 0
                    record["service_overlap_us_including_cuda_cold_start"] = overlap
                    together = Barrier(2)

                    def warm_series(kind):
                        spans = []
                        plan = plans[kind]
                        together.wait()
                        for i in range(8):
                            response = call(
                                sock, dict(job, id=f"{kind}-{i}", plan=plan["id"])
                            )
                            check(response["ok"], kind)
                            for row in response["trace"]:
                                assert (
                                    row["plan"] == plan["id"]
                                    and row["compute"] == plan["compute"]
                                )
                                spans.append((row["dispatch_us"], row["finish_us"]))
                        assert len(spans) == 24
                        return spans

                    before = int(busy.read_text())
                    with ThreadPoolExecutor(2) as clients:
                        gpu_steps, npu_steps = clients.map(warm_series, ["cuda", "npu"])
                    concurrent = sum(
                        max(0, min(b, d) - max(a, c))
                        for a, b in gpu_steps
                        for c, d in npu_steps
                    )
                    busy_delta = int(busy.read_text()) - before
                    assert concurrent > 0 and busy_delta > 0
                    record["warm_service"] = dict(
                        requests_per_device=8,
                        steps_per_device=24,
                        dispatch_overlap_us=concurrent,
                        npu_busy_delta_us=busy_delta,
                    )
                else:
                    check(
                        call(sock, dict(job, id="warm", plan=target["id"]))["ok"], dst
                    )
                moved = call(
                    sock, {"relocate": "held", "target": target["id"], "staging_mib": 1}
                )
                assert (
                    moved.get("snapshot", {}).get("payload_bytes")
                    == moved.get("destination", {}).get("payload_bytes")
                    == 10
                ), moved
                final = call(
                    sock,
                    {
                        "append_input": "held",
                        "chunk": {
                            "sequence": 0,
                            "end": True,
                            "data": {"offset": [0, 0]},
                        },
                    },
                )
                assert final["plan"] == target["id"], final
                transfer, = [r for r in final["trace"] if r["phase"] == "relocate"]
                assert transfer["resources"]["serialized_bytes"] == moved["serialized_bytes"] == moved["snapshot"]["bytes"] > 10
                steps = [r for r in final["trace"] if r["phase"] == "denoise"]
                assert [r["resources"]["noise_step"] for r in steps] == [0, 1, 2]
                assert [r["plan"] for r in steps] == [
                    source["id"],
                    target["id"],
                    target["id"],
                ]
                if check_workspace and dst == "npu":
                    # Appending new input invalidates the previous bound. The following step gets a fresh one.
                    actual = [step["reserved_work_mib"]["cpu:0"] for step in steps[1:]]
                    assert actual == [target["work_mib"]["cpu:0"], 1], actual
                    record["npu_work_after_guidance_mib"] = actual
                output = final["ok"]
                error = max(
                    abs(a - b) for a, b in zip(expected, output["latent"], strict=True)
                )
                assert output["device"].startswith(dst) and error < 0.002
                record["transfer"][src + "-to-" + dst] = dict(
                    output=output,
                    max_abs_error=error,
                    step_devices=[src, dst, dst],
                    transfer=moved,
                )
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("package", "python", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--check-workspace", action="store_true")
    a = cli.parse_args()
    a.output.write_text(json.dumps(run(a.package.resolve(), a.python, check_workspace=a.check_workspace), indent=2) + "\n")
