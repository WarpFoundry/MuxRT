"""Replay a microphone pause past its deadline through the shared service."""

import argparse
import json
import os
from pathlib import Path
import tempfile
import time
import wave

from tests.integration.audio_input import open_voice, piece
from tests.runtime.package_checkpoints import serve
from tests.integration.service import ROOT, call


def replay(catalog, wav, binary, baseline):
    with wave.open(str(wav)) as audio:
        pcm = audio.readframes(audio.getnframes())
    with tempfile.TemporaryDirectory() as tmp:
        with serve(Path(tmp), catalog, os.environ.copy(), binary=binary) as sock:
            def finish(ident):
                assert call(sock, open_voice(ident))["await_input"]
                return call(sock, piece(ident, 0, 0, pcm, True))["ok"]

            reference = finish("warm")
            ident = "microphone"
            opened = call(sock, dict(open_voice(ident), deadline_ms=500))
            assert opened.get("await_input"), opened
            early = call(sock, piece(ident, 0, 0, pcm[:32000], False))
            assert early.get("next_sequence") == 1, early
            snapshot = lambda: call(sock, {"resources": True})
            owners = lambda: [o for o in snapshot()["owners"] if o.get("request") == ident]
            active = owners()
            assert len(active) == 1 and active[0]["kind"] == "session", active
            until = time.monotonic() + 5
            while owners():
                assert time.monotonic() < until, "expired session still owns memory"
                time.sleep(0.01)
            late = piece(ident, 1, 16000, pcm[32000:], True)
            receipt = call(sock, late)
            if baseline:
                assert "unknown session" in receipt["error"], receipt
            else:
                assert receipt["error_kind"] == "deadline" and receipt["deadline_ms"] == 500, receipt
                assert receipt["release_state"] == "await_input" and receipt["release_pending"] is False
                assert receipt["plan"] == active[0]["plan"] and receipt["elapsed_ms"] >= 500
                assert receipt["id"] == ident and "trace" not in receipt
            assert "unknown session" in call(sock, late)["error"]
            recovered = finish(ident)
            assert recovered["token_ids"] == reference["token_ids"] and recovered["text"] == reference["text"]
            return dict(receipt=receipt, session_released=True, resumed_new_request=reference["text"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ["catalog", "wav", "report"]:
        p.add_argument(field, type=Path)
    p.add_argument("--baseline", type=Path)
    args = p.parse_args()
    result = replay(json.loads(args.catalog.read_text()), args.wav,
                    args.baseline.resolve() if args.baseline else ROOT / "target/release/muxrt",
                    args.baseline is not None)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
