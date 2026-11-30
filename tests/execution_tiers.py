"""Measure terminal BGE tiers on demand, then vary grantable GPU headroom with Whisper resident."""

import argparse
import base64
import concurrent.futures
import json
import os
import sys
import tempfile
from pathlib import Path

from compute_health import wait_for
from package_checkpoints import serve
from service import call


def trial(folder, config):
    plans = {p["model"]: p for p in config["plans"]}
    bge, asr = plans["bge-small-zh-v1.5"], plans["whisper-tiny"]
    (d,) = bge["compute"]
    cap = folder / "free-mib"

    def set_cap(value):
        staged = cap.with_suffix(".tmp")
        staged.write_text(str(value))
        staged.replace(cap)

    set_cap(15000)
    # Clamp a real provider reading, making pressure reproducible without an external GPU stressor.
    cmd = next(
        p["command"] for p in config["memory_probes"].values() if d in p["domains"]
    )
    wrapper = folder / "cap.py"
    wrapper.write_text("""import json,subprocess,sys
device, cap = sys.argv[1:3]
sample = json.loads(subprocess.check_output(sys.argv[3:]))
sample[device] = min(sample[device], int(open(cap).read()))
print(json.dumps(sample))
""")
    cmd.update(
        args=[str(wrapper), d, str(cap), cmd["program"], *cmd["args"]],
        program=sys.executable,
    )
    with serve(
        folder, config, os.environ | {"EDGE_CACHE": str(folder / "cache")}
    ) as sock:

        def state(p):
            return call(sock, {"instances": True})["instances"][p["id"]]

        def submit(i, word):
            return call(
                sock,
                {
                    "model": bge["model"],
                    "task": "embedding",
                    "id": str(i),
                    "trace": True,
                    "input": {"texts": [word], "return_usage": True},
                },
            )

        def transcribe():
            return call(
                sock,
                {
                    "model": asr["model"],
                    "task": "asr",
                    "id": "asr",
                    "input": {
                        "language": "en",
                        "max_tokens": 2,
                        "sample_rate": 16000,
                        "pcm_s16le": base64.b64encode(bytes(3200)).decode(),
                    },
                },
            )["ok"]

        expected_asr = transcribe()
        first_asr_load = state(asr)["lifecycle"]["last_load_ms"]
        assert call(sock, {"start_model": bge["id"]})["state"] in (
            "pending",
            "starting",
            "unloaded",
            "ready",
            "installing",
        )
        wait_for(lambda: state(bge), lambda r: r["state"] == "ready")
        assert all(v is None for v in state(bge)["execution_tiers"].values())
        words = ["one", "two", "six", "cat"]
        references = {w: submit(w, w)["ok"] for w in words}
        assert (
            state(bge)["execution_tiers"]["short-1"]
            and state(bge)["execution_tiers"]["short-4"] is None
        )

        def burst():
            with concurrent.futures.ThreadPoolExecutor(12) as workers:
                rows = list(workers.map(lambda i: submit(i, words[i % 4]), range(20)))
            turns = {}
            maximum_error = 0.0
            for i, row in enumerate(rows):
                expected = references[words[i % 4]]
                assert "ok" in row, row
                assert row["ok"]["usage"] == expected["usage"]
                got, want = row["ok"]["vectors"][0], expected["vectors"][0]
                maximum_error = max(
                    maximum_error,
                    max(abs(a - b) for a, b in zip(got, want, strict=True)),
                )
                tick = row["trace"][0]
                turns[tick["dispatch_us"]] = tick["execution_tier"]
            assert maximum_error < 1e-5, maximum_error
            return list(turns.values()), maximum_error

        burst()
        measured = state(bge)["execution_tiers"]
        assert measured["short-4"]

        def domain():
            return call(sock, {"resources": True})["domains"][d]

        def grant(n):
            # Keep any unrelated device promises and the system reserve in the cap.
            set_cap(2400)
            before = wait_for(domain, lambda v: v["observed_free_mib"] == 2400)
            raw = n + 2400 - before["grantable_mib"]
            set_cap(raw)
            wait_for(domain, lambda v: v["observed_free_mib"] == raw)

        one = measured["short-1"]["workspace"][d]
        four = measured["short-4"]["workspace"][d]
        session = bge["session_mib"][d]
        grant(max(one + session, four + 4 * session) + 4)
        wide, e1 = burst()
        assert any(v["width"] == 4 and v["source"] == "measured" for v in wide), wide
        grant(one + session + 2)
        narrow, e2 = burst()
        assert max(v["width"] for v in narrow) == 1 and any(
            v["blocked_by_memory"] for v in narrow
        )
        assert state(asr)["state"] == "ready"
        set_cap(15000)
        wait_for(domain, lambda v: v["grantable_mib"] > 2000)
        outside = submit("other", "other")["trace"][0]["execution_tier"]
        assert outside["id"] is None and outside["source"] == "declared"
        assert (
            transcribe() == expected_asr
            and state(asr)["lifecycle"]["last_load_ms"] == first_asr_load
        )
        return {
            "calibrated_tiers": measured,
            "wide_example": next(v for v in wide if v["width"] == 4),
            "wide_max_batch": max(v["width"] for v in wide),
            "tight_max_batch": 1,
            "tight_example": next(
                v for v in narrow if (v["blocked_by_memory"] or {}).get("width") == 4
            ),
            "outside_shape": outside,
            "max_absolute_embedding_error": max(e1, e2),
            "whisper_resident_and_output_matches": True,
            "controlled_provider_headroom": True,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        evidence = trial(Path(tmp), json.loads(args.catalog.read_text()))
    args.output.write_text(json.dumps(evidence, indent=2) + "\n")
