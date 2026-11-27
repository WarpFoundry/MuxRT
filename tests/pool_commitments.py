"""Run a paged language model and a diffusion package against one controlled VRAM sample."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from device_headroom import catalog, set_control, wait_domain
from package_checkpoints import serve
from packaged_models import reference
from service import ROOT, call
from service_relocation import wait_for


def trial(model, python):
    cat = catalog(
        "--gpu-only",
        "--python",
        python,
        "--kv-page-tokens",
        "8",
        "--kv-pool-mib",
        "256",
        "--context",
        "768",
        "--chunk",
        "32",
        model,
        ROOT / "examples/latent_denoiser",
    )
    llm, sampler = cat["plans"]
    (gpu,) = llm["compute"]
    cat["prewarm"] = [llm["id"]]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        sample = folder / "headroom.json"
        set_control(sample, json.dumps({gpu: cat["devices"][gpu]}))
        cat["memory_probes"]["cuda"]["command"] = {
            "program": "cat",
            "args": [str(sample)],
        }
        with serve(folder, cat, os.environ.copy()) as sock:
            wait_for(sock, llm["id"], "ready")
            set_control(sample, json.dumps({gpu: 520}))
            before = wait_domain(sock, gpu, lambda row: row["observed_free_mib"] == 520)
            owners = call(sock, {"resources": True})["owners"]
            pool = next(
                r for r in owners if r["kind"] == "resident" and r["plan"] == llm["id"]
            )["resident_pool_bytes"][gpu]
            assert pool == {"quota": 256 << 20, "allocated": 0, "sampled_allocated": 0}
            assert before["grantable_mib"] == 264
            need = (
                sampler["resident_mib"][gpu]
                + sampler["session_mib"][gpu]
                + sampler["batch_work_mib"][0][gpu]
            )
            assert before["grantable_mib"] < need <= before["observed_free_mib"]
            noise = [0.5, -0.25]
            out = call(
                sock,
                {
                    "id": "diffuse",
                    "model": sampler["model"],
                    "task": "sample-latent",
                    "input": {"noise": noise},
                    "deadline_ms": 20000,
                },
            )
            expected = reference(
                [
                    [v / 8 for v in row]
                    for row in [(2, -1, 1, 0, 3, -3), (-2, 3, 0, 1, 1, 2)]
                ],
                noise,
            )
            error = max(
                abs(x - y) for x, y in zip(out["ok"]["latent"], expected, strict=True)
            )
            assert error < 1e-6
            instances = call(sock, {"instances": True})["instances"]
            assert instances[llm["id"]]["state"] == "unloaded"
            set_control(sample, json.dumps({gpu: cat["devices"][gpu]}))
            turn = call(
                sock,
                {
                    "id": "language",
                    "task": "next-token",
                    "model": llm["model"],
                    "trace": True,
                    "input": {
                        "input_ids": list(range(40, 102)),
                        "select_ids": [17, 18, 19],
                    },
                    "deadline_ms": 30000,
                },
            )
            report = turn["trace"][-1]["resources"]
            backing = report["resident_pool_bytes"][gpu]["allocated"]
            assert (
                turn.get("ok")
                and 0 < backing == report["kv_pages"]["allocated_bytes"] < pool["quota"]
            )
            return {
                "device": gpu,
                "probe": "controlled GPU free MiB; both workers execute on CUDA",
                "before_competing_request": before,
                "resident_pool_bytes": pool,
                "competing_cold_mib": need,
                "donor_after_request": "unloaded",
                "diffusion_max_abs_error": error,
                "reloaded_model_allocated_bytes": backing,
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("python", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(trial(args.model.resolve(), args.python.resolve()), indent=2) + "\n"
    )
