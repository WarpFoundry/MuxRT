"""Lend host quota, unmap an LRU checkpoint and repay the CUDA worker after NPU launch."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from replays.integration.host_prefix_asr import predict, pressure_catalog, run_speech
from tests.harness.intel_npu import tensor
from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call

HOST = "cpu:0"
MIB = 1 << 20


def run(folder, qwen, speech, fixture):
    config = pressure_catalog(qwen, speech, "all")
    gpu, asr = config["plans"]
    catalog = json.loads(
        subprocess.check_output([sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", fixture])
    )
    (peer,) = catalog["plans"]
    (queue,) = peer["compute"]
    for field in ("compute_devices", "features"):
        config[field][queue] = catalog[field][queue]
    config["compute_probes"].update(catalog["compute_probes"])
    config["plugins"][peer["plugin"]] = catalog["plugins"][peer["plugin"]]
    config["plans"].append(peer)
    peer["load_work_mib"] = {HOST: 96}
    config["devices"][HOST] = (
        sum(p["resident_mib"][HOST] for p in config["plans"])
        + 96
        + peer["session_mib"][HOST]
        - 52
    )
    seed = [42 + 13 * i % 709 for i in range(63)]
    scope = gpu["options"]["prefix_share_scope"]
    branch = seed[:53] + [480, 481, 482, 483, 484, 485]
    env = dict(
        os.environ,
        MUXRT_CACHE=str(folder / "cache"),
        MUXRT_LOG_DIR=str(folder / "journal"),
    )
    with serve(folder, config, env) as sock:

        def state():
            return call(sock, {"instances": True})["instances"][gpu["id"]]["lifecycle"]

        def host_pool():
            owners = call(sock, {"resources": True})["owners"]
            return next(
                r["resident_pool_bytes"][HOST]
                for r in owners
                if r["kind"] == "resident" and r["plan"] == gpu["id"]
            )

        oracle = predict(sock, gpu, "cold", branch, "private")[0]
        predict(sock, gpu, "seed", seed, scope)
        predict(sock, gpu, "reuse", seed[:41], scope)
        voice = run_speech(sock, asr)
        assert "ok" in voice, voice
        before = host_pool()
        assert 0 < before["revocable_mib"] < 52
        load_time = state()["last_load_ms"]
        events = (folder / "journal" / "muxrt.jsonl").read_text().splitlines()
        pid = next(
            e["fields"]["worker_pid"]
            for line in events
            if (e := json.loads(line))["event"] == "instance_loaded"
            and e["fields"]["instance"]["plan"] == gpu["id"]
        )

        def resident_kib():
            return int(
                next(
                    row
                    for row in Path(f"/proc/{pid}/smaps_rollup")
                    .read_text()
                    .splitlines()
                    if row.startswith("Rss:")
                ).split()[1]
            )

        rss_before = resident_kib()
        data = fixture / "test_data_set_0"
        counter = (
            Path("/sys/bus/pci/devices") / queue.split(":", 1)[1] / "npu_busy_time_us"
        )
        busy = int(counter.read_text())
        reply = call(
            sock,
            {
                "id": "image",
                "plan": peer["id"],
                "task": peer["tasks"][0],
                "trace": True,
                "input": {"tensors": tensor(data / "input_0.pb")},
            },
        )
        assert "ok" in reply, reply
        elapsed = int(counter.read_text()) - busy
        expected = tensor(data / "output_0.pb")
        values = reply["ok"]["tensors"]
        assert values.keys() == expected.keys() and elapsed > 0
        for name, row in values.items():
            assert row["shape"] == expected[name]["shape"]
            assert all(
                abs(a - b) <= 0.1 + 0.02 * abs(b)
                for a, b in zip(row["values"], expected[name]["values"], strict=True)
            )
        life = state()
        loan, trim = life["last_pool_revocation"], life["last_memory_trim"]
        assert loan["domain"] == trim["domain"] == HOST, life
        assert (
            loan["revoked_mib"] == before["revocable_mib"] and trim["confirmed_mib"] > 0
        )
        after = host_pool()
        unmapped = trim["report"]["unmapped_bytes"]
        assert before["allocated"] - after["allocated"] == unmapped
        assert (
            before["quota"] - after["quota"]
            == (loan["revoked_mib"] + trim["confirmed_mib"]) * MIB
        )
        rss_after = resident_kib()
        assert rss_before - rss_after >= trim["confirmed_mib"] * 1024
        output, metrics, tokens = predict(sock, gpu, "resume", branch, scope)
        assert state()["last_load_ms"] == load_time and output == oracle
        assert metrics["prefix_lookup"]["restored_tokens"] == 40 and tokens == 19
        # New branches fill the reduced host tier and request optional repayment.
        for i in range(4):
            predict(sock, gpu, f"new{i}", [n + (i + 1) * 809 for n in seed], scope)
            grant = state().get("last_cache_grant", {})
            if grant.get("domain") == HOST:
                break
        assert grant.get("domain") == HOST and grant["granted_mib"] > 0, state()
        assert (
            host_pool()["quota"] > after["quota"]
            and state()["last_load_ms"] == load_time
        )
        return {
            "kv_format": gpu["options"]["kv_format"],
            "host_capacity_mib": config["devices"][HOST],
            "before": before,
            "after": after,
            "unused_returned_mib": loan["revoked_mib"],
            "trim": trim,
            "rss_drop_kib": rss_before - rss_after,
            "npu_busy_us": elapsed,
            "npu_output_matches": True,
            "qwen_scores_match": True,
            "resume": metrics["prefix_lookup"],
            "grant": grant,
            "final_pool": host_pool(),
            "qwen_worker_pid": pid,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("qwen", "speech", "fixture", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as path:
        result = run(
            Path(path),
            json.loads(args.qwen.read_text()),
            json.loads(args.speech.read_text()),
            args.fixture.resolve(),
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
