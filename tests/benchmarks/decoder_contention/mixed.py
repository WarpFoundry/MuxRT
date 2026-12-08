"""Replay a timestamped speech stream alongside generation, embedding and a CUDA decision."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import wave

from tests.benchmarks.decoder_contention.replay import stage_decision
from tests.integration.audio_input import open_voice, piece
from tests.integration.four_gpu_tasks import EVIDENCE, requests
from tests.integration.service import ROOT, call
from tests.runtime.package_checkpoints import measured_service


def dispatch_overlap_ms(start, end, turns):
    by_label = {}
    for label, dispatch, finish in turns:
        overlap = min(end, finish) - max(start, dispatch)
        if overlap > 0:
            by_label[label] = by_label.get(label, 0.) + overlap / 1000
    return by_label


def measured_turn(turn):
    timing = turn.get("resources") or {}
    row = {k: turn[k] for k in ("phase", "dispatch_us", "finish_us", "work", "tokens") if k in turn}
    row["worker_us"] = timing.get("worker_step_us")
    for key in ("worker_open_us", "worker_append_us"):
        if key in timing:
            row[key] = timing[key]
    if "yield_requested_us" in turn:
        row["yield_requested_us"] = turn["yield_requested_us"]
    return row


def attribute_chunks(chunks, trace, peer_turns):
    """Attribute service-clock intervals from accepted input to its next boundary."""
    groups = {}
    active = None
    for turn in trace:
        if "input_sequence" in turn:
            active = turn["input_sequence"]
            groups[active] = []
        if active is not None:
            groups[active].append(turn)
    assert sorted(groups) == list(range(len(chunks)))
    for seq, chunk in enumerate(chunks):
        turns = groups[seq]
        accepted = turns[0]["input_accepted_us"]
        first = turns[0]["dispatch_us"]
        end = turns[-1]["finish_us"]
        assert accepted <= first <= end
        occupied = sum(t["finish_us"] - t["dispatch_us"] for t in turns)
        chunk.update(
            input_sequence=seq,
            accepted_us=accepted,
            first_dispatch_us=first,
            first_wait_ms=(first - accepted) / 1000,
            service_elapsed_ms=(end - accepted) / 1000,
            asr_dispatch_ms=occupied / 1000,
            between_turns_ms=(end - first - occupied) / 1000,
            competing_dispatch_ms=dispatch_overlap_ms(accepted, end, peer_turns),
            turns=[measured_turn(t) for t in turns],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("generator", "asr", "embedding", "wav", "worker", "binary", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--scheduler-policy", default="interactive", choices=("interactive", "interactive-measured"))
    affinity = parser.add_mutually_exclusive_group()
    affinity.add_argument("--worker-cpus", type=int, nargs="+")
    affinity.add_argument("--role-cpus", type=json.loads, metavar="JSON",
                          help="CPU lists keyed by generation, asr, embedding or decision")
    parser.add_argument("--step-slice-ms", type=int, default=42)
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--profile", default="mtp-draft-int8")
    profiles.add_argument("--package-default", dest="profile", action="store_const", const=None,
                          help="use the generator package's default target")
    parser.add_argument(
        "--isolated-stream",
        action="store_true",
        help="Keep the same resident models and submit only audio during replay",
    )
    parser.add_argument("--coincident-arrivals", action="store_true",
                        help="Schedule all three peer requests at the audio chunk boundary")
    parser.add_argument("--response-target-ms", type=int)
    parser.add_argument("--stream-priority", type=int, default=0,
                        help="priority of the live ASR stream (historical replay: 0)")
    parser.add_argument("--decision-priority", type=int, default=8,
                        help="request priority for the CUDA decision peer (historical replay: 8)")
    parser.add_argument("--embedding-input", type=Path, help="use a frozen JSON embedding request body")
    parser.add_argument("--asr-outside-pool-mib", type=int, nargs="?", default=192, const=None,
                        help="override the ASR partition in MiB; pass without a value to use the release declaration")
    args = parser.parse_args()
    ref = json.loads((EVIDENCE / "reference.json").read_text())
    _, speech, embed, _ = requests(args.wav, ref)
    embedding_digest = None
    if args.embedding_input:
        body = args.embedding_input.read_bytes()
        embed["input"] = json.loads(body)
        embedding_digest = hashlib.sha256(body).hexdigest()
    panel = ROOT / "tests/evidence/mtp-decode/qwen35-08b/panel.jsonl.gz"
    with gzip.open(panel, "rt") as inp:
        prompt = json.loads(next(inp))["input_ids"]
    with wave.open(str(args.wav)) as inp:
        assert (
            inp.getframerate() == 16000
            and inp.getsampwidth() == 2
            and inp.getnchannels() == 1
        )
        pcm = inp.readframes(inp.getnframes())
    with (
        TemporaryDirectory(dir=args.generator.resolve().parent) as folder,
        TemporaryDirectory() as ipc,
    ):
        folder = Path(folder)
        probe = stage_decision(folder)
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            OMP_NUM_THREADS="4",
            MUXRT_MODEL_PYTHON=str(args.worker.resolve()),
            MUXRT_CACHE=str(folder / "cache"),
            MUXRT_POLICY=args.scheduler_policy,
            MUXRT_MEASURE_WORKER_STEPS="1",
        )
        packages = [args.generator, args.asr, args.embedding, probe]
        rows = [
            dict(path=str(p.resolve()), prewarm=False, outside_pool_mib=mib)
            for p, mib in zip(packages, [1280, args.asr_outside_pool_mib, 192, 768])
        ]
        if args.asr_outside_pool_mib is None:
            del rows[1]["outside_pool_mib"]
        roles = ("generation", "asr", "embedding", "decision")
        placement = args.role_cpus or {}
        if placement.keys() - set(roles):
            parser.error("unknown workload role in --role-cpus")
        for role, row in zip(roles, rows, strict=True):
            cpus = args.worker_cpus or placement.get(role)
            if cpus is not None:
                row["worker_cpus"] = cpus
        if args.profile is not None:
            rows[0]["profile"] = args.profile
        dep = folder / "deployment.json"
        dep.write_text(json.dumps(dict(models=rows, step_slice_ms=args.step_slice_ms)))
        cfg = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    str(ROOT / "products/muxrt/tools/catalog.py"),
                    "--deployment",
                    str(dep),
                ],
                env=env,
            )
        )
        assert cfg["step_slice_ms"] == args.step_slice_ms
        assert len(cfg["plans"]) == 4
        assert all(p.get("fixed_memory") is not None for p in cfg["plans"])
        devices = {tuple(p["compute"]) for p in cfg["plans"]}
        assert len(devices) == 1 and all(
            len(d) == 1 and d[0].startswith("cuda:") for d in devices
        )
        gen = dict(
            model=json.loads((args.generator / "muxrt_model.json").read_text())[
                "model"
            ],
            task="rsi-generate",
            trace=True,
            input=dict(input_ids=prompt, output_tokens=128),
        )
        decision = dict(
            model="decision-probe",
            task="decision",
            trace=True,
            priority=args.decision_priority,
            input=dict(features=[0.0, 1.0]),
        )
        with measured_service(Path(ipc), cfg, env, binary=args.binary.resolve()) as (sock, controller_digest):
            controls = {}
            jobs = dict(generation=gen, embedding=embed, decision=decision)
            for role, job in {"asr": speech, **jobs}.items():
                response = call(sock, dict(job, id="isolated-" + role))
                assert "ok" in response, (role, response.get("error"))
                controls[role] = response["ok"]

            def grants():
                ledger = call(sock, {"resources": True})
                return {
                    o["plan"]: o["reserved_mib"]
                    for o in ledger["owners"]
                    if o["kind"] == "resident"
                }

            initial_grants = grants()
            assert len(initial_grants) == len(packages)
            stream = "paced-audio"
            opened = call(sock, dict(open_voice(stream), priority=args.stream_priority))
            assert opened["await_input"]
            origin = time.monotonic()

            def run_at(due, job):
                time.sleep(max(0, origin + due - time.monotonic()))
                arrived = time.monotonic() - origin
                response = call(sock, job)
                done = time.monotonic() - origin
                assert "error" not in response, response
                return response, dict(due_s=due, submitted_s=arrived, completed_s=done)

            peer_samples = []
            peer_turns = []
            partials = []
            chunks = []
            with ThreadPoolExecutor(4) as pool:
                for seq, offset in enumerate(range(0, len(pcm), 64000)):
                    block = pcm[offset : offset + 64000]
                    due = (offset + len(block)) / 32000
                    pending = {
                        role: pool.submit(
                            run_at, due if args.coincident_arrivals else due + delay,
                            dict(jobs[role], id=f"{role}-{seq}")
                        )
                        for role, delay in [
                            ("generation", -0.08),
                            ("embedding", 0.01),
                            ("decision", 0.02),
                        ]
                        if not args.isolated_stream
                    }
                    final = offset + len(block) == len(pcm)
                    command = piece(stream, seq, offset // 2, block, final)
                    if args.response_target_ms is not None:
                        command["response_target_ms"] = args.response_target_ms
                    audio, wall = run_at(due, command)
                    assert (
                        audio.get("ok", {}).get("token_ids")
                        == controls["asr"]["token_ids"]
                        if final
                        else audio.get("await_input")
                        and audio.get("next_sequence") == seq + 1
                    ), audio
                    if not final:
                        partials.append(audio["partial"])
                    chunks.append(
                        dict(
                            **wall,
                            audio_end_s=due,
                            lag_ms=1000 * (wall["completed_s"] - due),
                        )
                    )
                    for role, f in pending.items():
                        reply, wall = f.result()
                        trace = reply["trace"]
                        peer_turns.extend((role, t["phase"], t["dispatch_us"], t["finish_us"]) for t in trace)
                        value = reply["ok"]
                        control = controls[role]
                        if role == "generation":
                            assert value["token_ids"] == control["token_ids"]
                        else:
                            assert value == control
                        peer_samples.append(
                            dict(
                                role=role,
                                **({"verification": {k: value[k] for k in
                                    ("proposed_tokens", "accepted_tokens", "verification_steps")
                                    if k in value}, "prefill_turns": [
                                    {k: t[k] for k in ("phase", "dispatch_us", "finish_us")}
                                    for t in trace if t["phase"].startswith("prefill")
                                ]} if role == "generation" else {}),
                                **{role + "_turns": [measured_turn(t) for t in trace]},
                                **wall,
                                **({"accepted_us": reply["request_accepted_us"]} if "request_accepted_us" in reply else {}),
                                queue_ms=reply["first_dispatch_ms"],
                                first_dispatch_us=trace[0]["dispatch_us"],
                                dispatch_ms=sum(t["finish_us"] - t["dispatch_us"] for t in trace) / 1000,
                                elapsed_ms=reply["elapsed_ms"],
                            )
                        )
            attribute_chunks(chunks, audio["trace"], [(role, start, end) for role, _, start, end in peer_turns])
            phases = [(f"{role}/{phase}", start, end) for role, phase, start, end in peer_turns]
            phases.extend((f"asr/{t['phase']}", t["dispatch_us"], t["finish_us"]) for t in audio["trace"])
            for row in peer_samples:
                end = row["first_dispatch_us"]
                begin = row.get("accepted_us", end - 1000 * row["queue_ms"])
                assert begin <= end
                row["queue_overlap_ms"] = dispatch_overlap_ms(begin, end, phases)
            # A missed soft target still returns a boundary that accepts cancellation.
            check_id = "cancel-after-boundary"
            assert call(sock, dict(open_voice(check_id), priority=args.stream_priority))["await_input"]
            check = piece(check_id, 0, 0, pcm[:64000], False)
            if args.response_target_ms is not None:
                assert "error" in call(sock, dict(check, response_target_ms=0))
                check["response_target_ms"] = 1
            assert call(sock, check)["next_sequence"] == 1
            assert call(sock, {"cancel": check_id})["cancel_requested"]
            assert "error" in call(sock, piece(check_id, 1, 32000, b"", True))
            assert (
                call(sock, dict(decision, id="peer-after-cancel"))["ok"]
                == controls["decision"]
            )
            ledger = call(sock, {"resources": True})
            assert grants() == initial_grants
            assert not any(
                r["kind"] in ("workspace", "session") for r in ledger["owners"]
            )
            plans = call(sock, {"models": True})["plans"]
            instances = call(sock, {"instances": True})["instances"]
            bindings = {}
            encoders = {}
            for plan, description in plans.items():
                if "stage_bindings" in description:
                    confirmed = instances[plan]["load_report"]["stage_bindings"]
                    assert confirmed == description["stage_bindings"]
                    bindings[plan] = confirmed
                if "result_encoder" in description:
                    confirmed = instances[plan]["load_report"]["result_encoder"]
                    assert confirmed == description["result_encoder"]
                    encoders[plan] = confirmed
            for role, job in {"asr": speech, **jobs}.items():
                cpus = args.worker_cpus or placement.get(role)
                if cpus is not None:
                    (plan_id,) = [p["id"] for p in cfg["plans"] if p["model"] == job["model"]]
                    pid = instances[plan_id]["host_cpu"]["pid"]
                    assert os.sched_getaffinity(pid) == set(cpus)
            result = dict(
                journal_enabled=call(sock, {"observability": True})["enabled"],
                **({"worker_cpus": args.worker_cpus} if args.worker_cpus else {}),
                **({"role_cpus": placement} if placement else {}),
                controller_sha256=controller_digest,
                stage_bindings=bindings,
                **({"result_encoders": encoders} if encoders else {}),
                **(dict(peer_arrivals="coincident", generation_tokens=controls["generation"]["token_ids"],
                        embedding_control=controls["embedding"], decision_control=controls["decision"])
                   if args.coincident_arrivals else {}),
                scheduler_policy=args.scheduler_policy,
                workload="isolated-stream" if args.isolated_stream else "mixed",
                stream_priority=args.stream_priority,
                peer_priorities={role: job.get("priority", 0) for role, job in jobs.items()},
                **({"embedding_input_sha256": embedding_digest} if embedding_digest else {}),
                response_target_ms=args.response_target_ms,
                cancellation_checked=True,
                fixed_grants_unchanged=True,
                partials=partials,
                final_tokens=audio["ok"]["token_ids"],
                audio_sha256=ref["asr"]["audio_sha256"],
                audio_samples=len(pcm) // 2,
                transcript=audio["ok"]["text"],
                all_peers_match_isolated=True,
                final_tokens_match_one_shot=True,
                clip_seconds=len(pcm) / 32000,
                profile=args.profile,
                generated_tokens_per_request=128,
                slice_ms=cfg["step_slice_ms"],
                plans=[p["id"] for p in cfg["plans"]],
                reservations=[
                    o["reserved_mib"]
                    for o in ledger["owners"]
                    if o["kind"] == "resident"
                ],
                audio_chunks=chunks,
                peers=peer_samples,
            )
            args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
