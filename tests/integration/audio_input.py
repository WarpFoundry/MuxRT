"""Replay ordered microphone chunks and another task on the same deployed GPU."""
import argparse
import base64
import json
from pathlib import Path
import os
import signal
import subprocess
import tempfile
import time
import wave

from tests.integration.four_gpu_tasks import requests, EVIDENCE
from tests.integration.service import ROOT, call


def open_voice(ident, interval=4000):
    return dict(id=ident, task="asr-stream", model="whisper-tiny", trace=True,
                input=dict(sample_rate=16000, language="en", preview_interval_ms=interval, max_tokens=96))


def piece(ident, sequence, start, pcm, end):
    return dict(append_input=ident, chunk=dict(sequence=sequence, end=end,
                data=dict(start_sample=start, pcm_s16le=base64.b64encode(pcm).decode())))


def replay(catalog, wav):
    ref = json.loads((EVIDENCE / "reference.json").read_text())
    _, speech, embed, _ = requests(wav, ref)
    with wave.open(str(wav)) as audio:
        pcm = audio.readframes(audio.getnframes())
    with tempfile.TemporaryDirectory() as temp:
        sock = Path(temp) / "muxrt.sock"
        server = subprocess.Popen([ROOT/"target/release/muxrt", "serve", catalog, sock], start_new_session=True)
        try:
            for _ in range(500):
                if sock.exists() or server.poll() is not None:
                    break
                time.sleep(0.01)
            control = call(sock, speech)["ok"]
            baseline = call(sock, embed)["ok"]
            idle = call(sock, {"resources": True})
            ident = "microphone"
            ready = call(sock, open_voice(ident))
            assert ready["await_input"] and ready["next_sequence"] == 0
            listening = call(sock, {"resources": True})
            bad_seq = call(sock, piece(ident, 1, 0, pcm[:64000], False))
            assert "expected input sequence 0" in bad_seq["error"]
            partials = []
            start = time.perf_counter()
            for seq, offset in enumerate(range(0, len(pcm), 64000)):
                block = pcm[offset:offset+64000]
                final = offset + len(block) == len(pcm)
                reply = call(sock, piece(ident, seq, offset//2, block, final))
                if final:
                    break
                assert reply["next_sequence"] == seq + 1, reply
                update = reply["partial"]
                assert update["accepted_samples"] == (offset+len(block))//2
                partials.append(dict(ms=(time.perf_counter()-start)*1000, **update))
                if seq == 0:
                    peer = call(sock, dict(embed, id="while-parked"))
                    assert peer["ok"] == baseline
            assert any(p["text"] for p in partials) and reply["ok"]["text"] == ref["asr"]["transcript"]
            assert reply["ok"]["token_ids"] == control["token_ids"]
            assert reply["ok"]["audio_samples"] == len(pcm)//2
            finished = call(sock, {"resources": True})
            plan = next(p for p in json.loads(catalog.read_text())["plans"] if p["id"] == reply["plan"])
            live = [r for r in listening["owners"] if r["kind"] == "session"]
            fixed = plan.get("fixed_memory") is not None
            separate_session = {} if fixed else plan["session_mib"]
            expected = dict(kind="session", plan=plan["id"], request=ident, reserved_mib=separate_session)
            if not fixed and plan.get("lazy_session_domains"):
                zeros = {d: 0 for d in plan["lazy_session_domains"]}
                expected.update(session_allocated_bytes=zeros, sampled_session_bytes=zeros)
            assert live == [expected]
            for snap in (idle, listening, finished):
                assert all(r["kind"] != "workspace" for r in snap["owners"])
                for domain, stats in snap["domains"].items():
                    assert sum(r["reserved_mib"].get(domain, 0) for r in snap["owners"]) == stats["reserved_mib"]
            for domain, size in plan["session_mib"].items():
                base = idle["domains"][domain]["reserved_mib"]
                assert listening["domains"][domain]["reserved_mib"] == base + separate_session.get(domain, 0)
                assert finished["domains"][domain]["reserved_mib"] == base
                if fixed:
                    owner, = [r for r in idle["owners"] if r.get("plan") == plan["id"] and r["kind"] == "resident"]
                    assert owner["reserved_mib"][domain] >= plan["resident_mib"][domain] + size
            trace = reply["trace"]
            device, = plan["compute"]
            held = [t["resources"]["session_allocated_bytes"][device] for t in trace
                    if device in t["resources"].get("session_allocated_bytes", {})]
            if plan.get("lazy_session_domains"):
                encoded = [t["resources"]["session_allocated_bytes"][device] for t in trace if t["phase"] == "asr_encode"]
                assert min(held) == 0 < max(encoded) < max(held) <= plan["session_mib"][device] * 1048576
            boundaries = [t["turn"] for t in trace if t["phase"] == "asr_listen"]
            assert boundaries[1] < peer["trace"][0]["turn"] < boundaries[2]
            assert len(boundaries) == len(partials)+1
            for t in trace:
                if t["phase"] == "asr_encode":
                    assert t["reserved_work_mib"] == ({} if fixed else plan["work_mib"])
                    assert t["work"]["unit"] == "audio_samples"
            assert call(sock, open_voice("cancelled"))["await_input"]
            assert call(sock, {"cancel":"cancelled"})["cancel_requested"]
            assert "error" in call(sock, piece("cancelled", 0, 0, pcm[:20], True))
            assert call(sock, open_voice("offset"))["await_input"]
            rejected = call(sock, piece("offset", 0, 100, pcm[:20], True))
            assert "audio offset" in rejected["error"]
            assert rejected["next_sequence"] == 0
            retry = call(sock, piece("offset", 0, 0, pcm, True))
            assert retry["ok"]["token_ids"] == control["token_ids"]
            assert call(sock, dict(speech, id="healthy"))["ok"] == control
            return dict(audio_sha256=ref["asr"]["audio_sha256"], device=reply["plan"], audio_samples=len(pcm)//2,
                        resource_snapshots=dict(idle=idle, listening=listening, finished=finished),
                        partials=partials, final=reply["ok"], matches_one_shot_tokens=True,
                        offset_retry_matches=True, sequence_error=bad_seq["error"], offset_error=rejected["error"],
                        embedding_turn=peer["trace"][0]["turn"], boundary_turns=boundaries,
                        reported_private_cuda_bytes=held,
                        encoded_samples=[t["work"]["count"] for t in trace if t["phase"]=="asr_encode"])
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
            server.wait(timeout=20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "wav", "report"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.report.write_text(json.dumps(replay(args.catalog, args.wav), indent=2) + "\n")
