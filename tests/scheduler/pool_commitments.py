"""Run a paged language model and a diffusion package against one controlled VRAM sample."""

import argparse
import json
import os
import tempfile
from statistics import median
from pathlib import Path

from tests.scheduler.device_headroom import catalog, set_control, wait_domain
from tests.runtime.package_checkpoints import serve
from tests.integration.packaged_models import reference
from tests.integration.service import ROOT, call
from tests.integration.service_relocation import wait_for


def trial(model, python, binary, observed, revoke):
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
        ROOT / "products/muxrt/examples/latent_denoiser",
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
        with serve(folder, cat, os.environ.copy(), binary=binary) as sock:
            wait_for(sock, llm["id"], "ready")
            set_control(sample, json.dumps({gpu: observed}))
            before = wait_domain(
                sock, gpu, lambda row: row["observed_free_mib"] == observed
            )
            owners = call(sock, {"resources": True})["owners"]
            pool = next(
                r for r in owners if r["kind"] == "resident" and r["plan"] == llm["id"]
            )["resident_pool_bytes"][gpu]
            assert (
                pool["quota"] == 256 << 20
                and pool["allocated"] == pool["sampled_allocated"] == 0
            )
            assert before["grantable_mib"] == observed - 256
            load = call(sock, {"instances": True})["instances"][llm["id"]]["lifecycle"][
                "last_load_ms"
            ]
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
            state = instances[llm["id"]]["state"]
            lifecycle = instances[llm["id"]]["lifecycle"]
            retired = lifecycle.get("last_pool_revocation")
            if revoke:
                assert state == "ready" and "last_unload" not in lifecycle
                requested = need - before["grantable_mib"]
                assert retired["requested_mib"] == retired["revoked_mib"] == requested
                resident = next(
                    r
                    for r in call(sock, {"resources": True})["owners"]
                    if r["kind"] == "resident" and r["plan"] == llm["id"]
                )
                assert (
                    resident["reserved_mib"][gpu]
                    == llm["resident_mib"][gpu] - requested
                )
                remaining = resident["resident_pool_bytes"][gpu]
                assert (
                    remaining["quota"] == (256 - requested) << 20
                    and remaining["allocated"] == 0
                )
            else:
                assert state == "unloaded" and "last_unload" in lifecycle
            set_control(sample, json.dumps({gpu: cat["devices"][gpu]}))
            wait_domain(
                sock, gpu, lambda row: row["observed_free_mib"] == cat["devices"][gpu]
            )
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
            history = turn["instance_lifecycle"][llm["id"]]
            if revoke:
                assert history["last_load_ms"] == load and "last_unload" not in history
                if observed == need:
                    assert history["last_cache_grant"]["granted_mib"] > 0
            return {
                "device": gpu,
                "probe": "controlled GPU free MiB; both workers execute on CUDA",
                "before_competing_request": before,
                "resident_pool_bytes": pool,
                "competing_cold_mib": need,
                "donor_after_request": state,
                "revocation": retired,
                "foreground_elapsed_ms": out["elapsed_ms"],
                "first_model_load_ms": load,
                "followup_model_load_record_ms": history["last_load_ms"],
                "followup_model_elapsed_ms": turn["elapsed_ms"],
                "followup_output": turn["ok"],
                "followup_grant": history.get("last_cache_grant"),
                "diffusion_max_abs_error": error,
                "followup_model_allocated_bytes": backing,
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("python", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--baseline", type=Path, help="engine binary built before pool revocation"
    )
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    engines = [("revocation", ROOT / "target/release/muxrt")]
    if args.baseline:
        engines.append(("unload", args.baseline.resolve()))
    report = {}
    for observed in (520, 393):
        runs = []
        for index in range(args.repeat):
            row = {}
            for label, binary in engines if index % 2 == 0 else reversed(engines):
                row[label] = trial(
                    args.model.resolve(),
                    args.python.resolve(),
                    binary,
                    observed,
                    label == "revocation",
                )
            if args.baseline:
                assert (
                    row["unload"]["followup_output"]
                    == row["revocation"]["followup_output"]
                )
            runs.append(row)
        report[str(observed)] = {
            "runs": runs,
            "median_ms": {
                label: {
                    phase: median(row[label][phase] for row in runs)
                    for phase in ("foreground_elapsed_ms", "followup_model_elapsed_ms")
                }
                for label, _ in engines
            },
        }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
