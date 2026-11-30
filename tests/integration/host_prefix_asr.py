"""Replay cache pressure from a cold Whisper request and then resume a Qwen prompt branch."""

import argparse
import base64
import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path
from time import perf_counter

from tests.runtime.package_checkpoints import serve
from tests.integration.service import call


def pressure_catalog(qwen, speech, policy):
    config = deepcopy(qwen)
    (plan,) = config["plans"]
    (domain,) = plan["compute"]
    asr = deepcopy(next(p for p in speech["plans"] if p["model"] == "whisper-tiny"))
    config["plugins"][asr["plugin"]] = speech["plugins"][asr["plugin"]]
    config["plans"].append(asr)
    host_mib = plan["options"]["prefix_host_mib"]
    if policy == "device":
        plan["options"].pop("prefix_host_min_hits", None)
        del plan["options"]["prefix_host_mib"]
        plan["resident_mib"]["cpu:0"] -= host_mib
    else:
        plan["options"]["prefix_host_min_hits"] = int(policy == "reused")
    # The cold ASR launch briefly competes with the idle model's pages and snapshots.
    asr["load_work_mib"] = {domain: 900}
    config["devices"][domain] = (
        plan["resident_mib"][domain]
        + asr["resident_mib"][domain]
        + 900
        + asr["session_mib"][domain]
        - 94
    )
    return config


def predict(sock, plan, name, tokens, scope):
    reply = call(
        sock,
        {
            "id": name,
            "plan": plan["id"],
            "task": "next-token",
            "trace": True,
            "input": {
                "input_ids": tokens,
                "select_ids": [42, 43, 44, 45, 46],
                "prefix_share_scope": scope,
            },
        },
    )
    assert "ok" in reply, reply
    steps = [t for t in reply["trace"] if t["phase"] == "prefill"]
    return reply["ok"], steps[0]["resources"], sum(t["tokens"] for t in steps)


def run_speech(sock, asr):
    return call(
        sock,
        {
            "id": "voice",
            "plan": asr["id"],
            "priority": 8,
            "task": "asr",
            "trace": True,
            "input": {
                "language": "en",
                "max_tokens": 2,
                "sample_rate": 16000,
                "pcm_s16le": base64.b64encode(bytes(3200)).decode(),
            },
        },
    )


def trial(folder, qwen, speech, policy):
    config = pressure_catalog(qwen, speech, policy)
    plan, asr = config["plans"]
    host_mib = plan["options"].get("prefix_host_mib", 0)
    (domain,) = plan["compute"]
    seed = [42 + 13 * i % 709 for i in range(63)]
    branch = seed[:53] + [480, 481, 482, 483, 484, 485]
    scope = plan["options"]["prefix_share_scope"]
    with serve(
        folder, config, os.environ | {"MUXRT_CACHE": str(folder / "cache")}
    ) as sock:
        oracle, _, _ = predict(sock, plan, "cold", branch, "private")
        predict(sock, plan, "seed", seed, scope)
        _, earlier, _ = predict(sock, plan, "reuse", seed[:41], scope)
        assert earlier["prefix_lookup"]["restored_tokens"] == 40

        def load_time():
            return call(sock, {"instances": True})["instances"][plan["id"]][
                "lifecycle"
            ]["last_load_ms"]

        loaded_at = load_time()
        start = perf_counter()
        speech_reply = run_speech(sock, asr)
        asr_ms = (perf_counter() - start) * 1000
        assert "ok" in speech_reply, speech_reply

        def owner():
            rows = call(sock, {"resources": True})["owners"]
            return next(
                row
                for row in rows
                if row["kind"] == "resident" and row["plan"] == plan["id"]
            )

        retained = owner()
        start = perf_counter()
        output, after, prefill = predict(sock, plan, "resume", branch, scope)
        resume_ms = (perf_counter() - start) * 1000
        assert output == oracle and load_time() == loaded_at
        lookup = after["prefix_lookup"]
        if policy != "device":
            assert lookup["source"] == "host" and lookup["restored_tokens"] == 40, (
                lookup,
                retained,
            )
            assert (
                0
                < retained["resident_pool_bytes"]["cpu:0"]["allocated"]
                <= host_mib << 20
            )
            assert after["host_prefix_cache"]["writebacks"] == (
                1 if policy == "reused" else 3
            )
            _, private, private_work = predict(
                sock, plan, "other-scope", branch, "private"
            )
            assert "prefix_lookup" not in private and private_work == len(branch)
        return {
            "asr": speech_reply["ok"],
            "asr_ms": asr_ms,
            "resume_ms": resume_ms,
            "prefill_tokens": prefill,
            "lookup": lookup,
            "after_asr": retained,
            "same_qwen_worker": True,
            "cold_scores_match": True,
            "host_cache": after.get("host_prefix_cache"),
            "device_capacity_mib": config["devices"][domain],
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("qwen_catalog", "speech_catalog", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--pairs", type=int, default=1)
    args = p.parse_args()
    if args.pairs < 1:
        p.error("--pairs must be positive")
    qwen = json.loads(args.qwen_catalog.read_text())
    speech = json.loads(args.speech_catalog.read_text())
    pairs = []
    for i in range(args.pairs):
        pair = {}
        policies = ("device", "all", "reused")
        for policy in policies[i % 3 :] + policies[: i % 3]:
            with tempfile.TemporaryDirectory() as path:
                pair[policy] = trial(Path(path), qwen, speech, policy)
        for policy in ("all", "reused"):
            assert pair["device"]["asr"] == pair[policy]["asr"]
            assert pair["device"]["prefill_tokens"] > pair[policy]["prefill_tokens"]
        pairs.append(pair)
    report = {"kv_format": qwen["plans"][0]["options"]["kv_format"], "pairs": pairs}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
