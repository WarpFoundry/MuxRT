"""Keep a real streaming utterance warm while other CUDA workers fund a diffusion step."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import wave

from tests.integration.audio_input import open_voice, piece
from tests.integration.four_gpu_tasks import EVIDENCE, requests
from tests.runtime.package_checkpoints import job as guided_request, serve
from tests.scheduler.reclaim_donors import packages
from tests.integration.service import ROOT, call


def replay(root, cfg, wav, slack, urgent, baseline):
    cfg = deepcopy(cfg)
    reference = json.loads((EVIDENCE / "reference.json").read_text())
    _, speech, _, _ = requests(wav, reference)
    with wave.open(str(wav)) as audio:
        pcm = audio.readframes(audio.getnframes())
    a, b, diffusion, voice = cfg["plans"]
    (domain,) = voice["compute"]
    diffusion.pop("batch_work_mib")
    diffusion.pop("step_batch")
    diffusion["session_mib"][domain] = 352
    cfg["devices"][domain] = (
        sum(p["resident_mib"][domain] for p in cfg["plans"])
        + voice["session_mib"][domain]
        + diffusion["session_mib"][domain]
        + diffusion["work_mib"][domain]
        - 4
    )
    env = os.environ | {"MUXRT_CACHE": str(root / "cache"), "MUXRT_POLICY": "interactive"}
    with serve(root, cfg, env, binary=baseline or ROOT / "target/release/muxrt") as sock:
        result = call(sock, speech)["ok"]
        assert result["text"] == reference["asr"]["transcript"]
        guided = guided_request("borrower")
        latent = call(sock, dict(guided, task="sample-latent", id="control"))["ok"]

        def lookup(plan, ident):
            job = dict(
                id=ident,
                task="score-path",
                plan=plan["id"],
                trace=True,
                input={"indices": [124083, 874, 524287, 301, 247]},
            )
            row = call(sock, job)
            assert row.get("ok") == {"score": -2}, row.get("error")
            return row["trace"][-1]["resources"]

        for p in (a, b):
            assert lookup(p, "load-" + p["model"])["reclaimable_mib"][domain] == 2
        live = open_voice("utterance", interval=1000)
        if slack:
            live["deadline_ms"] = slack
        assert call(sock, live)["await_input"]
        mid = 64000
        first = call(sock, piece(live["id"], 0, 0, pcm[:mid], False))
        assert (
            first["next_sequence"] == 1
            and first["partial"]["transcribed_samples"] == mid // 2
        )
        if urgent:
            guided["deadline_ms"] = urgent
        opened = call(sock, guided)
        assert opened.get("partial") == {"completed_noise_steps": 1}, opened.get(
            "error"
        )
        state = call(sock, {"resources": True})
        held = {o["request"] for o in state["owners"] if o["kind"] == "session"}
        assert {live["id"], guided["id"]} <= held
        instances = call(sock, {"instances": True})["instances"]
        donors = {}
        for p in (a, b, voice):
            life = instances[p["id"]]["lifecycle"]
            assert "last_unload" not in life
            if trim := life.get("last_memory_trim"):
                donors[p["model"]] = dict(
                    requested_mib=trim["requested_mib"],
                    confirmed_mib=trim["confirmed_mib"],
                )
        protect = slack and not urgent and not baseline
        assert set(donors) == (
            {a["model"], b["model"]} if protect else {voice["model"]}
        ), donors
        assert sum(r["confirmed_mib"] for r in donors.values()) >= 4
        final = call(
            sock,
            dict(
                append_input=guided["id"],
                chunk=dict(sequence=0, end=True, data={"offset": [0, 0]}),
            ),
        )
        assert final.get("ok") == latent, final.get("error")
        resumed = call(sock, piece(live["id"], 1, mid // 2, pcm[mid:], True))
        assert resumed.get("ok", {}).get("token_ids") == result["token_ids"], (
            resumed.get("error")
        )
        assert (
            resumed["ok"]["text"] == result["text"]
            and resumed["ok"]["audio_samples"] == len(pcm) // 2
        )
        if slack:
            assert resumed["elapsed_ms"] < slack
        for p in (a, b):
            lookup(p, "resume-" + p["model"])
        return dict(
            device=domain,
            budget_mib=cfg["devices"][domain],
            audio_deadline_ms=slack,
            diffusion_deadline_ms=urgent,
            donors=donors,
            elapsed_audio_ms=resumed["elapsed_ms"],
            partial=first["partial"]["text"],
            transcript=result["text"],
            audio_sha256=reference["asr"]["audio_sha256"],
            tokens_equal=True,
            latent=latent,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("python")
    for name in ("catalog", "wav", "report"):
        p.add_argument(name, type=Path)
    p.add_argument("--baseline", type=Path)
    args = p.parse_args()
    original = json.loads(args.catalog.read_text())
    voice = next(p for p in original["plans"] if "asr-stream" in p["tasks"])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = packages(root, args.python)
        cfg["plans"].append(voice)
        cfg["plugins"][voice["plugin"]] = original["plugins"][voice["plugin"]]
        results = {}
        if args.baseline:
            results["baseline"] = replay(
                root, cfg, args.wav, 5000, None, args.baseline.resolve()
            )
        for name, slack, urgent in [
            ("timed", 5000, None),
            ("untimed", None, None),
            ("earlier_borrower", 5000, 1000),
        ]:
            results[name] = replay(root, cfg, args.wav, slack, urgent, None)
    args.report.write_text(json.dumps(results, indent=2) + "\n")
