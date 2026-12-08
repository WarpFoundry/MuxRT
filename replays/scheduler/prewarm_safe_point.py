"""Compare manual NPU starts during ordinary and deadline-bound CUDA work."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile

from replays.runtime.compute_health import wait_for
from replays.integration.host_prefix_asr import predict
from tests.harness.intel_npu import classify_sample
from tests.harness.package_checkpoints import serve
from replays.scheduler.prewarm_quota import quota_catalog
from replays.scheduler.prewarm_release import held_worker
from tests.harness.service import ROOT, call


def commands(logs, plan):
    for path in sorted(logs.glob("*.jsonl")):
        for line in path.read_text().splitlines(keepends=True):
            if line.endswith("\n"):
                event = json.loads(line)
                fields = event["fields"]
                if (
                    event["event"] == "worker_command"
                    and fields["instance"]["plan"] == plan
                ):
                    yield fields


def trial(folder, catalog, sample, binary, *, old=False, timed=False):
    folder.mkdir()
    config = deepcopy(catalog)
    gpu, npu = config["plans"]
    host = "cpu:0"
    gpu["options"].update(prefix_cache_mib=28, prefix_host_min_hits=0)
    config["devices"][host] = gpu["resident_mib"][host] + npu["resident_mib"][host]
    logs = folder / "logs"
    env = os.environ | dict(
        MUXRT_CACHE=str(folder / "cache"), MUXRT_LOG_DIR=str(logs), MUXRT_LOG_LEVEL="debug"
    )
    with (
        serve(folder, config, env, binary=binary) as sock,
        ThreadPoolExecutor(1) as clients,
    ):

        def state(plan):
            return call(sock, {"instances": True})["instances"][plan["id"]]

        def pool():
            owners = call(sock, {"resources": True})["owners"]
            return next(
                r["resident_pool_bytes"][host]
                for r in owners
                if r["kind"] == "resident" and r["plan"] == gpu["id"]
            )

        scope = gpu["options"]["prefix_share_scope"]
        tokens = list(range(42, 85))
        expected = predict(sock, gpu, "seed", tokens, scope)[0]
        predict(sock, gpu, "displace", list(range(700, 725)), scope)
        job = dict(
            id="active",
            plan=gpu["id"],
            task="next-token",
            input={
                "input_ids": list(range(1000, 1161)),
                "select_ids": [42, 43, 44],
                "prefix_share_scope": "private",
            },
        )
        if timed:
            job["deadline_ms"] = 60000
        before = pool()
        with held_worker(sock, logs, gpu["id"]):
            pending = clients.submit(call, sock, job)
            wait_for(lambda: state(gpu), lambda row: row["state"] == "busy")
            assert call(sock, {"start_model": npu["id"]})["plan"] == npu["id"]
            status = wait_for(
                lambda: (
                    (state(npu)["lifecycle"] or {}).get("prewarm", {}).get("status")
                ),
                lambda s: s in ("waiting_safe_point", "skipped_capacity"),
            )
            assert status == ("skipped_capacity" if old else "waiting_safe_point"), (
                status
            )
            held = pool()
            assert (
                held["allocated"] == before["allocated"]
                and held["quota"] == before["quota"]
            )
            assert not held.get("revocation_pending_mib") and not pending.done()
        active = pending.result(timeout=45)["ok"]
        if old:
            assert call(sock, {"start_model": npu["id"]})["plan"] == npu["id"]
        wait_for(lambda: state(npu), lambda r: r["state"] == "ready")
        rows = list(commands(logs, gpu["id"]))
        recall = next(i for i, r in enumerate(rows) if r["op"] == "revoke_pool")
        ticks = [
            i
            for i, r in enumerate(rows)
            if r.get("request_id") == "active" and r["op"] == "tick"
        ]
        assert len(ticks) > 1, rows
        later = sum(i > recall for i in ticks)
        assert (later > 0) == (not timed and not old), (ticks, recall)
        digit, us = classify_sample(sock, npu, sample)
        score, _, recomputed = predict(sock, gpu, "resume", tokens, scope)
        assert score == expected
        return dict(
            start_status=status,
            start_calls=2 if old else 1,
            deadline_ms=job.get("deadline_ms"),
            quota_held_bytes=held["quota"],
            allocated_held_bytes=held["allocated"],
            first_recall_mib=rows[recall]["requested_mib"],
            active_ticks=len(ticks),
            active_ticks_after_recall=later,
            npu_class=digit,
            npu_busy_us=us,
            resume_prefill_tokens=recomputed,
            active_output=active,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("qwen_catalog", "fixture", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    catalog = quota_catalog(args.qwen_catalog, args.fixture)
    sample = args.fixture / "test_data_set_0"
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        runs = {}
        if args.baseline:
            runs["before"] = trial(
                base / "before", catalog, sample, args.baseline.resolve(), old=True
            )
        for mode in ("ordinary", "timed"):
            runs[mode] = trial(
                base / mode,
                catalog,
                sample,
                ROOT / "target/release/muxrt",
                timed=mode == "timed",
            )
        reference = runs["ordinary"]["active_output"]
        assert all(r["active_output"] == reference for r in runs.values())
    args.output.write_text(json.dumps(runs, indent=2) + "\n")
