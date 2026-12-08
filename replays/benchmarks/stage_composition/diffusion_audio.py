"""Replay Whisper input chunks against concurrent DDIM requests on one fixed-grant GPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
import wave

from replays.benchmarks.decoder_contention.mixed import attribute_chunks
from tests.harness.audio_input import open_voice, piece
from tests.harness.four_gpu_tasks import EVIDENCE, requests
from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import measured_service


def trial(folder, cfg, env, binary, speech, pcm, staged, *, denoising=None):
    with measured_service(folder, cfg, env, binary=binary) as (sock, controller_digest):
        job = dict(
            model="latent-denoiser",
            task="sample-latent",
            priority=0,
            trace=True,
            input={"noise": [0.5, -0.25]},
        )
        if denoising:
            job.update(denoising)
        expected_steps = job["input"].get("steps", 3)
        control = call(sock, dict(job, id="control"))
        assert "ok" in control, control
        speech_control = call(sock, dict(speech, id="control-asr"))
        assert "ok" in speech_control, (staged, speech_control)
        transcript = speech_control["ok"]

        def owners():
            return {
                r["plan"]: r["reserved_mib"]
                for r in call(sock, {"resources": True})["owners"]
                if r["kind"] == "resident"
            }

        grants = owners()
        assert len(grants) == 2
        states = call(sock, {"instances": True})["instances"]
        assert all(r["state"] == "ready" for r in states.values())
        bindings = {
            k: v["load_report"]["stage_bindings"]
            for k, v in states.items()
            if isinstance(v.get("load_report"), dict)
            and "stage_bindings" in v["load_report"]
        }
        assert len(bindings) == (2 if staged else 0), bindings
        audio_id = "foreground"
        assert call(sock, open_voice(audio_id))["await_input"]
        chunks, turns, pending, service_us, widths = [], [], [], [], []
        publications = []
        start = monotonic()
        with ThreadPoolExecutor(max_workers=9) as pool:
            for seq, offset in enumerate(range(0, len(pcm), 64000)):
                block = pcm[offset : offset + 64000]
                # A burst of identical requests per chunk leaves background work queued.
                for n in range(8):
                    pending.append(
                        pool.submit(call, sock, dict(job, id=f"latent-{seq}-{n}"))
                    )
                cmd = piece(
                    audio_id, seq, offset // 2, block, offset + len(block) == len(pcm)
                )
                cmd["response_target_ms"] = 120
                before = monotonic()
                reply = call(sock, cmd)
                assert "error" not in reply, reply
                chunks.append({"lag_ms": (monotonic() - before) * 1000})
            for future in pending:
                out = future.result()
                assert out["ok"] == control["ok"], out
                trace = [r for r in out["trace"] if r["phase"] == "denoise"]
                counts = [r["work"]["count"] for r in trace]
                assert sum(counts) == expected_steps and all(r["work"]["unit"] == "noise_steps" for r in trace)
                widths.extend(counts)
                for r in trace:
                    if "yield_requested_us" in r:
                        assert r["dispatch_us"] <= r["yield_requested_us"] <= r["finish_us"]
                        publications.append({k: r[k] for k in ("dispatch_us", "yield_requested_us", "finish_us", "work")})
                service_us.extend(r["finish_us"] - r["dispatch_us"] for r in trace)
                turns.extend(
                    ("denoise", r["dispatch_us"], r["finish_us"]) for r in trace
                )
        elapsed = monotonic() - start
        assert (
            reply["ok"]["token_ids"] == transcript["token_ids"] and owners() == grants
        )
        attribute_chunks(chunks, reply["trace"], turns)
        first, last = chunks[0]["accepted_us"], chunks[-1]["turns"][-1]["finish_us"]
        interleaved = sum(first <= start <= last for _, start, _ in turns)
        assert interleaved > 0
        return dict(
            staged=staged,
            controller_sha256=controller_digest,
            audio_pcm_sha256=hashlib.sha256(pcm).hexdigest(),
            denoise_publications=publications,
            batches=len(pending),
            denoise_steps=sum(widths),
            turn_widths=widths,
            denoise_turns_during_stream=interleaved,
            latent=control["ok"],
            transcript=transcript["text"],
            token_ids=transcript["token_ids"],
            chunk_response_ms=[r["lag_ms"] for r in chunks],
            audio_turn_widths=[[t["tokens"] for t in chunk["turns"] if t["tokens"]] for chunk in chunks],
            fixed_grants=grants,
            bindings=bindings,
            denoise_turn_us=service_us,
            total_seconds=elapsed,
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("worker", "binary", "asr", "wav", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--step-slice-ms", type=int)
    args = cli.parse_args()
    ref = json.loads((EVIDENCE / "reference.json").read_text())
    _, speech, _, _ = requests(args.wav, ref)
    with wave.open(str(args.wav)) as wav:
        pcm = wav.readframes(wav.getnframes())
    rows = []
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        env = dict(
            os.environ,
            MUXRT_MODEL_PYTHON=str(args.worker.absolute()),
            MUXRT_CATALOG_TOOL=str(ROOT / "src/products/muxrt/tools/catalog.py"),
            MUXRT_CACHE=str(folder / "cache"),
            OMP_NUM_THREADS="4",
            HF_HUB_OFFLINE="1",
        )
        deployment = dict(
            models=[
                dict(path=str(p.resolve()), prewarm=False)
                for p in (args.asr, ROOT / "src/products/muxrt/examples/latent_denoiser")
            ]
        )
        p = folder / "deployment.json"
        p.write_text(json.dumps(deployment))
        catalog = subprocess.check_output(
            [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", "--deployment", p,
             *(["--step-slice-ms", str(args.step_slice_ms)] if args.step_slice_ms is not None else [])], env=env
        )
        for staged in (False, True, True, False):
            cfg = json.loads(catalog)
            if not staged:
                for plan in cfg["plans"]:
                    del plan["stage_composition"]
            rows.append(
                trial(folder, cfg, env, args.binary.resolve(), speech, pcm, staged)
            )
        for row in rows[1:]:
            for key in ("fixed_grants", "latent", "token_ids", "denoise_steps"):
                assert row[key] == rows[0][key], key
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
