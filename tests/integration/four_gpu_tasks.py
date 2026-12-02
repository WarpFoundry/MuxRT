"""Replay four real models through one local service and one CUDA device."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import wave

from tests.integration.service import ROOT, call, chat

EVIDENCE = ROOT / "tests/evidence/small-gpu"


def requests(wav, reference):
    assert hashlib.sha256(wav.read_bytes()).hexdigest() == reference["asr"]["audio_sha256"]
    with wave.open(str(wav)) as source:
        pcm = source.readframes(source.getnframes())
    return [
        chat("generate", "Copy these words exactly: " + "red blue green gold " * 16, 48),
        dict(id="speech", model="whisper-tiny", task="asr", trace=True, priority=4,
             input=dict(language="en", sample_rate=16000, max_tokens=96,
                        pcm_s16le=base64.b64encode(pcm).decode())),
        dict(id="embed", model="bge-small-zh-v1.5", task="embedding", trace=True,
             priority=8, input=dict(texts=reference["embedding"]["text"])),
        dict(id="decision", model="kev-0.8b", task="classify", trace=True, priority=8,
             input=dict(state="The parcel was delivered to Marie.", question="Who received the parcel?",
                        options=["David", "Marie"])),
    ]


def replay(catalog, wav):
    reference = json.loads((EVIDENCE / "reference.json").read_text())
    jobs = requests(wav, reference)
    plans = {p["model"]: p for p in json.loads(catalog.read_text())["plans"]}
    device, = {tuple(plans[job["model"]]["compute"]) for job in jobs}
    assert len(device) == 1 and device[0].startswith("cuda:")
    with tempfile.TemporaryDirectory() as tmp:
        sock = Path(tmp) / "muxrt.sock"
        target_dir = ROOT / os.environ.get("CARGO_TARGET_DIR", "target")
        proc = subprocess.Popen([target_dir / "release/muxrt", "serve", catalog, sock],
                                env={**os.environ, "HF_HUB_OFFLINE": "1"}, start_new_session=True)
        try:
            for _ in range(500):
                if sock.exists() or proc.poll() is not None:
                    break
                time.sleep(0.01)
            standalone = {}
            for job in jobs:
                reply = call(sock, dict(job, id="alone-" + job["id"]))
                assert "ok" in reply, (job["id"], reply)
                standalone[job["id"]] = reply["ok"]
            with ThreadPoolExecutor(4) as clients:
                generation = clients.submit(call, sock, jobs[0])
                time.sleep(0.10)
                others = [clients.submit(call, sock, job) for job in jobs[1:]]
                replies = [future.result() for future in [generation, *others]]
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=20)

    report = {}
    for job, reply in zip(jobs, replies):
        key = job["id"]
        assert "ok" in reply and reply["plan"] == plans[job["model"]]["id"], (key, reply)
        result = reply["ok"]
        assert result == standalone[key], f"mixed output changed for {key}"
        if key == "speech":
            assert result["text"] == reference["asr"]["transcript"]
        elif key == "embed":
            query, *documents = result["vectors"]
            assert all(len(row) == 512 for row in [query, *documents])
            scores = [sum(x*y for x, y in zip(query, doc)) for doc in documents]
            assert all(math.isclose(a, b, abs_tol=1e-4) for a, b in
                       zip(scores, reference["embedding"]["similarities"]))
            result = dict(shape=[3, 512], scores=scores)
        elif key == "decision":
            assert result["option_index"] == 1
        else:
            expected = json.loads((EVIDENCE / "coexist.json").read_text())["background"]["ok"]
            assert result == expected
        report[key] = dict(model=job["model"], plan=reply["plan"], output=result,
                           elapsed_ms=reply["elapsed_ms"], trace=reply["trace"])

    background = report["generate"]["trace"]
    for task in ("speech", "embed", "decision"):
        trace = report[task]["trace"]
        assert background[0]["turn"] < trace[0]["turn"] <= trace[-1]["turn"] < background[-1]["turn"], task
    return dict(device=device[0], audio_sha256=reference["asr"]["audio_sha256"],
                mixed_matches_standalone=True, tasks=report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "wav", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(replay(args.catalog, args.wav), ensure_ascii=False, indent=2)+"\n")
