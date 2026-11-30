"""Replay the same sampled VRAM headroom with a listening ASR session and a warm embedding model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import time

from tests.integration.audio_input import open_voice
from tests.scheduler.device_headroom import set_control, wait_domain
from tests.integration.four_gpu_tasks import EVIDENCE, requests
from tests.runtime.package_checkpoints import serve
from tests.integration.service import call


def trial(catalog, embed, lazy):
    config = json.loads(catalog.read_text())
    plans = {p["model"]: p for p in config["plans"]}
    asr, bge = plans["whisper-tiny"], plans[embed["model"]]
    (device,) = asr["compute"]
    assert device in asr["lazy_session_domains"] and bge["compute"] == [device]
    if not lazy:
        del asr["lazy_session_domains"]
    need = bge["session_mib"][device] + bge["work_mib"][device]
    promised = asr["session_mib"][device]
    margin = need + promised // 2
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        control = root / "available.json"
        set_control(control, json.dumps({device: config["devices"][device]}))
        (sampler,) = [
            s for s in config["memory_probes"].values() if s["domains"] == [device]
        ]
        sampler["command"] = dict(program="/bin/cat", args=[str(control)])
        with serve(root, config, os.environ | {"HF_HUB_OFFLINE": "1"}) as sock:
            baseline = call(sock, dict(embed, id="warm"))["ok"]
            assert call(sock, open_voice("listener"))["await_input"]
            set_control(control, json.dumps({device: margin}))
            expected = margin - (promised if lazy else 0)
            pressure = wait_domain(
                sock,
                device,
                lambda r: (
                    r["observed_free_mib"] == margin and r["grantable_mib"] == expected
                ),
            )
            with ThreadPoolExecutor(1) as pool:
                peer = pool.submit(
                    call, sock, dict(embed, id="peer", deadline_ms=10000)
                )
                if lazy:
                    # The provider samples once a second. Check the future through a second low sample.
                    previous_age = pressure["probe_age_ms"]
                    end = time.monotonic() + 4
                    while time.monotonic() < end:
                        row = call(sock, {"resources": True})["domains"][device]
                        assert row["grantable_mib"] < need and not peer.done(), row
                        if row["probe_age_ms"] < previous_age:
                            break
                        previous_age = row["probe_age_ms"]
                        time.sleep(0.04)
                    else:
                        raise TimeoutError("no second pressure sample")
                    assert call(sock, {"cancel": "listener"})["cancel_requested"]
                reply = peer.result(timeout=10)
                assert reply["ok"] == baseline, reply
                after = call(sock, {"resources": True})
                sessions = [
                    r["request"] for r in after["owners"] if r["kind"] == "session"
                ]
                assert sessions == ([] if lazy else ["listener"])
                if not lazy:
                    assert call(sock, {"cancel": "listener"})["cancel_requested"]
            return dict(
                device=device,
                controlled_sample_mib=margin,
                private_asr_reservation_mib=promised,
                embedding_required_mib=need,
                grantable_with_listener_mib=pressure["grantable_mib"],
                sessions_at_embedding_completion=sessions,
                same_embedding_as_reference=True,
                first_dispatch_ms=reply["first_dispatch_ms"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "wav", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    ref = json.loads((EVIDENCE / "reference.json").read_text())
    _, _, embed, _ = requests(args.wav, ref)
    result = {
        name: trial(args.catalog, embed, enabled)
        for name, enabled in [("legacy", False), ("lazy", True)]
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
