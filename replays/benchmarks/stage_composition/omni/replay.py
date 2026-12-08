"""Compare scheduled multimodal Thinker stages against the checkpoint's greedy generate."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
import wave

from tests.harness.four_gpu_tasks import EVIDENCE
from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import measured_service


def stage(package, checkpoint, group_text=False, text_attention=False, *, installed_turn=False):
    package.mkdir()
    dest = package / "checkpoint"
    dest.mkdir()
    files = ["runner.py"]
    shutil.copyfile(Path(__file__).with_name("runner.py"), package / "runner.py")
    for source in sorted(checkpoint.iterdir()):
        if source.name in (
            "spk_dict.pt",
            "configuration.json",
        ) or source.suffix not in (".safetensors", ".txt", ".json"):
            continue
        os.link(source, dest / source.name)
        files.append("checkpoint/" + source.name)
    slots, providers, entrypoints = {}, {}, {}
    for stage, id in (
        ("audio", "thinker.audio"),
        ("vision", "thinker.vision"),
        ("text", "thinker.causal"),
    ):
        contract = dict(name=id, version=1, attributes=dict(dtype="bf16"))
        slots[stage] = {"forward": dict(requires=contract, provider=id)}
        providers[id] = dict(offers=contract, devices=["cuda"])
    if installed_turn or group_text:
        name = "muxrt.committed-turn" if installed_turn else "thinker.greedy-four"
        contract = dict(name="muxrt.committed-turn", version=1)
        slots["text"]["turn"] = dict(requires=contract, provider=name)
        providers[name] = dict(offers=contract, devices=["cuda"])
        entrypoints[name] = (dict(source="installed", entrypoint="runtime.cooperation:bind_turn")
                             if installed_turn else "text_turn:bind")
    if text_attention:
        name = "thinker.text-axis"
        contract = dict(name="thinker.text-decode", version=1, attributes=dict(dtype="bf16", input="single-token"))
        slots["text"]["decode"] = dict(requires=contract, provider=name)
        providers[name] = dict(offers=contract, devices=["cuda"])
        entrypoints[name] = "text_attention:bind_text_attention"
    for entrypoint in entrypoints.values():
        if isinstance(entrypoint, dict):
            continue
        filename = entrypoint.split(":")[0] + ".py"
        shutil.copyfile(Path(__file__).with_name(filename), package / filename)
        files.append(filename)
    target = dict(
        resident_mib={"$device": 10880, "cpu:0": 10000},
        work_mib={"$device": 768},
        session_mib={"$device": 160},
        stage_composition=dict(stages=slots, providers=providers),
        max_sessions=2,
    )
    if entrypoints:
        target["stage_entrypoints"] = entrypoints
    spec = dict(
        abi=1,
        model="omni-thinker",
        tasks=["respond", "reference"],
        files=files,
        entrypoint="runner:load",
        targets={"cuda": target},
    )
    (package / "muxrt_model.json").write_text(json.dumps(spec))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "worker", "binary", "wav", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--paired-repeats", type=int, default=0, help="repeat warmed staged and reference calls in alternating order")
    p.add_argument("--text-attention", action="store_true", help="bind causal attention for equal-axis text positions")
    turns = p.add_mutually_exclusive_group()
    turns.add_argument("--installed-turn", action="store_true", help="bind the installed cooperative turn to text decode")
    turns.add_argument("--group-text", action="store_true", help="bind the four-token cooperative text turn")
    p.add_argument("--step-slice-ms", type=int, help="soft service budget for each cooperative dispatch")
    args = p.parse_args()
    if args.paired_repeats < 0:
        p.error("--paired-repeats must be nonnegative")
    ref = json.loads((EVIDENCE / "reference.json").read_text())
    assert (
        hashlib.sha256(args.wav.read_bytes()).hexdigest() == ref["asr"]["audio_sha256"]
    )
    with wave.open(str(args.wav)) as w:
        pcm = base64.b64encode(w.readframes(64000)).decode()
    rgb = base64.b64encode(bytes([255, 0, 0]) * (112 * 112)).decode()
    inputs = [
        ("image", dict(rgb=rgb, text="What is the dominant color?")),
        ("audio", dict(pcm=pcm, text="Transcribe this recording.")),
        (
            "both",
            dict(
                rgb=rgb, pcm=pcm, text="What color is the image and what do you hear?"
            ),
        ),
    ]
    with TemporaryDirectory(dir=args.checkpoint.resolve().parent) as tmp:
        root = Path(tmp)
        pkg = root / "release"
        stage(pkg, args.checkpoint, args.group_text, args.text_attention, installed_turn=args.installed_turn)
        env = dict(
            os.environ,
            MUXRT_CATALOG_TOOL=str(ROOT / "src/products/muxrt/tools/catalog.py"),
            MUXRT_MODEL_PYTHON=str(args.worker.resolve()),
            MUXRT_CACHE=str(root / "cache"),
            HF_HUB_OFFLINE="1",
            OMP_NUM_THREADS="4",
            MUXRT_POLICY="round-robin",
        )
        deployment = {
            "models": [
                dict(
                    path=str(pkg), prewarm=False, outside_pool_mib=1280, max_sessions=2
                )
            ]
        }
        declaration = root / "deployment.json"
        declaration.write_text(json.dumps(deployment))
        cfg = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    ROOT / "src/products/muxrt/tools/catalog.py",
                    "--deployment",
                    declaration,
                    *(["--step-slice-ms", str(args.step_slice_ms)] if args.step_slice_ms else []),
                ],
                env=env,
            )
        )
        with measured_service(root, cfg, env, binary=args.binary.resolve()) as (sock, controller_digest):
            (plan_id,) = call(sock, {"models": True})["plans"]
            start_ns = time.perf_counter_ns()
            started = call(sock, {"start_model": plan_id})
            assert "error" not in started, started
            deadline = time.monotonic() + 240
            while True:
                status = call(sock, {"instances": True})["instances"][plan_id]
                if status["state"] == "ready":
                    ready_ms = (time.perf_counter_ns() - start_ns) / 1e6
                    break
                if status["recovery"] or time.monotonic() >= deadline:
                    raise RuntimeError(status)
                time.sleep(0.1)
            rows = []
            for name, data in inputs:
                job = dict(model="omni-thinker", input=data, trace=True)
                baseline = call(sock, dict(job, id=name + "-ref", task="reference"))
                assert "ok" in baseline, baseline
                response = call(sock, dict(job, id=name, task="respond"))
                assert response.get("ok") == baseline["ok"], (baseline, response)
                expected = {
                    "image": ["vision"],
                    "audio": ["audio"],
                    "both": ["audio", "vision"],
                }[name]
                phases = [turn["phase"] for turn in response["trace"]]
                prefix = expected + ["prefill"]
                assert phases[:len(prefix)] == prefix and all(p == "decode" for p in phases[len(prefix):]), phases
                counts = [t["work"]["count"] for t in response["trace"][len(prefix):]]
                assert sum(counts) == len(response["ok"]["token_ids"]) - 1, counts
                assert all(1 <= n <= (4 if args.group_text or args.installed_turn else 1) for n in counts), counts
                rows.append(
                    dict(
                        input=name,
                        output=response["ok"],
                        phases=phases,
                        decode_turn_tokens=counts,
                        elapsed_ms=response["elapsed_ms"],
                        reference_elapsed_ms=baseline["elapsed_ms"],
                    )
                )
            paired = []
            for repeat in range(args.paired_repeats):
                for index, ((name, data), warm) in enumerate(zip(inputs, rows, strict=True)):
                    order = ("respond", "reference") if (repeat + index) % 2 == 0 else ("reference", "respond")
                    samples = {}
                    for task in order:
                        start = time.perf_counter_ns()
                        reply = call(sock, dict(id=f"{repeat}-{name}-{task}", plan=plan_id, task=task,
                                                input=data, trace=True))
                        wall = (time.perf_counter_ns() - start) / 1e6
                        assert reply.get("ok") == warm["output"], (name, task, reply)
                        samples[task] = dict(service_ms=reply["elapsed_ms"], client_ms=wall)
                    paired.append(dict(input=name, repeat=repeat, order=order, samples=samples))
            with ThreadPoolExecutor(2) as pool:
                jobs = [
                    pool.submit(
                        call,
                        sock,
                        dict(
                            id="overlap-" + name,
                            model="omni-thinker",
                            task="respond",
                            input=data,
                            trace=True,
                        ),
                    )
                    for name, data in inputs[:2]
                ]
                outputs = [future.result() for future in jobs]
            for response, row in zip(outputs, rows, strict=False):
                assert response.get("ok") == row["output"], response
            first = [response["trace"][0]["dispatch_us"] for response in outputs]
            last = [response["trace"][-1]["finish_us"] for response in outputs]
            assert max(first) < min(last), (first, last)
            plan, instance = next(
                iter(call(sock, {"instances": True})["instances"].items())
            )
            evidence = dict(
                plan=plan,
                bindings=instance["load_report"]["stage_bindings"],
                requests=rows,
                interleaved_image_audio_match=True,
                overlap_us=min(last) - max(first),
                ready_ms=ready_ms,
                step_slice_ms=args.step_slice_ms,
                worker_pid=instance["host_cpu"]["pid"],
                fixed_mib=instance["load_report"]["fixed_memory"]["reserved_mib"],
                controller_sha256=controller_digest,
            )
            if paired:
                evidence["paired"] = paired
            args.output.write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
