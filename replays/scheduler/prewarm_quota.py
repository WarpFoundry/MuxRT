"""Start Intel NPU inference while a CUDA prefix cache returns unused host quota."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from replays.runtime.compute_health import wait_for
from replays.integration.host_prefix_asr import predict
from tests.harness.intel_npu import classify_sample, tensor
from tests.harness.package_checkpoints import serve
from replays.scheduler.prewarm_release import held_worker
from tests.harness.service import ROOT, call


def trial(folder, original, sample, binary, old, *, direct=False):
    folder.mkdir()
    config = deepcopy(original)
    gpu, npu = config["plans"]
    # One GPU checkpoint fits. An unrelated prompt moves the earlier checkpoints to host.
    gpu["options"].update(prefix_cache_mib=28, prefix_host_min_hits=0)
    host = "cpu:0"
    cap = gpu["resident_mib"][host] + npu["resident_mib"][host]
    config["devices"][host] = cap
    logs = folder / "logs"
    env = os.environ | {
        "MUXRT_CACHE": str(folder / "cache"),
        "MUXRT_LOG_DIR": str(logs),
        "MUXRT_LOG_LEVEL": "debug",
    }
    with (
        serve(folder, config, env, binary=binary) as sock,
        ThreadPoolExecutor(1) as clients,
    ):

        def instance(plan):
            return call(sock, {"instances": True})["instances"][plan["id"]]

        def pool():
            rows = call(sock, {"resources": True})["owners"]
            owner = next(
                r for r in rows if r["kind"] == "resident" and r["plan"] == gpu["id"]
            )
            return owner["resident_pool_bytes"][host]

        tokens = list(range(42, 85))
        scope = gpu["options"]["prefix_share_scope"]
        expected = predict(sock, gpu, "seed", tokens, scope)[0]
        load_ms = instance(gpu)["lifecycle"]["last_load_ms"]
        predict(sock, gpu, "displace", list(range(700, 725)), scope)
        before = pool()
        assert 0 < before["allocated"] < before["quota"], before
        request = {
            "id": "on-demand",
            "plan": npu["id"],
            "task": npu["tasks"][0],
            "input": {"tensors": tensor(sample / "input_0.pb")},
        }
        with held_worker(sock, logs, gpu["id"]):
            if not direct:
                pending = clients.submit(call, sock, request)
                wait_for(
                    lambda: instance(gpu), lambda row: row["state"] == "maintenance"
                )
                assert call(sock, {"cancel": "on-demand"})["cancel_requested"]
                assert pending.result(timeout=8)["error"] == "cancelled"
            assert call(sock, {"start_model": npu["id"]})["plan"] == npu["id"]
            status = wait_for(
                lambda: (
                    (instance(npu)["lifecycle"] or {}).get("prewarm", {}).get("status")
                ),
                lambda s: s in ("waiting_quota", "skipped_capacity"),
            )
            assert status == ("skipped_capacity" if old else "waiting_quota")
            recall = pool()
            assert (
                recall["quota"] == before["quota"]
                and recall["allocated"] == before["allocated"]
            )
            if not old:
                assert recall["revocation_pending_mib"] > 0
        receipt = wait_for(
            lambda: instance(gpu)["lifecycle"].get("last_pool_revocation", {}),
            lambda row: row.get("revoked_mib", 0) > 0,
        )
        if old:
            assert call(sock, {"start_model": npu["id"]})["plan"] == npu["id"]
        wait_for(lambda: instance(npu), lambda row: row["state"] == "ready")
        ready_pool = pool()
        digit, us = classify_sample(sock, npu, sample)
        after = pool()
        assert before["allocated"] == after["allocated"]
        assert before["quota"] - ready_pool["quota"] == receipt["revoked_mib"] << 20
        assert receipt["revoked_mib"] == receipt["requested_mib"]
        if not old:
            assert receipt["requested_mib"] == recall["revocation_pending_mib"]
            assert "revocation_pending_mib" not in after
        score, resume, recomputed = predict(sock, gpu, "resume", tokens, scope)
        assert score == expected and recomputed == len(tokens) - 40
        assert resume["prefix_lookup"]["source"] == "host", resume["prefix_lookup"]
        assert instance(gpu)["lifecycle"]["last_load_ms"] == load_ms
        return dict(
            host_budget_mib=cap,
            quota_before_bytes=before["quota"],
            quota_after_bytes=after["quota"],
            allocated_before_bytes=before["allocated"],
            allocated_after_bytes=after["allocated"],
            revoked_mib=receipt["revoked_mib"],
            additional_revoked_at_inference_mib=(ready_pool["quota"] - after["quota"])
            >> 20,
            start_status=status,
            npu_start_requests=2 if old else 1,
            npu_class=digit,
            npu_busy_delta_us=us,
            prompt_tokens=len(tokens),
            resume_prefill_tokens=recomputed,
            resume_source=resume["prefix_lookup"]["source"],
        )


def quota_catalog(qwen_catalog, fixture):
    config = json.loads(qwen_catalog.read_text())
    npu_cfg = json.loads(
        subprocess.check_output(
            [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", fixture.resolve()]
        )
    )
    (npu,) = npu_cfg["plans"]
    config["plans"].append(npu)
    for key in ("compute_devices", "features", "compute_probes", "plugins"):
        config[key].update(npu_cfg[key])
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("qwen_catalog", "fixture", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    config = quota_catalog(args.qwen_catalog, args.fixture)
    sample = args.fixture / "test_data_set_0"
    runs = {}
    with tempfile.TemporaryDirectory() as tmp:
        if args.baseline:
            runs["before"] = trial(
                Path(tmp) / "before", config, sample, args.baseline.resolve(), True
            )
        runs["after"] = trial(
            Path(tmp) / "after", config, sample, ROOT / "target/release/muxrt", False
        )
        runs["direct_start"] = trial(
            Path(tmp) / "direct",
            config,
            sample,
            ROOT / "target/release/muxrt",
            False,
            direct=True,
        )
    args.output.write_text(json.dumps(runs, indent=2) + "\n")
