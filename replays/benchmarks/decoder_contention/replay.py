"""Replay foreground decisions during real single-GPU speculative generation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from tests.harness.service import call
from tests.harness.package_checkpoints import measured_service


def stage_decision(work):
    front = work / "decision"
    front.mkdir()
    shutil.copyfile(Path(__file__).with_name("decision.py"), front / "decision.py")
    manifest = dict(
        abi=1,
        model="decision-probe",
        tasks=["decision"],
        entrypoint="decision:load",
        files=["decision.py"],
        targets={
            "cuda": dict(
                resident_mib={"$device": 1600, "cpu:0": 512},
                work_mib={"$device": 16},
                session_mib={"$device": 8},
                task_runner=dict(entrypoint="decision:bind"),
            )
        },
    )
    (front / "muxrt_model.json").write_text(json.dumps(manifest))
    return front


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "panel", "binary", "worker", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--decoder", type=Path, required=True)
    p.add_argument("--slice-ms", type=int, default=42)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--tokens", type=int, default=160)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[3]
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        MUXRT_MODEL_PYTHON=str(args.worker.resolve()),
        MUXRT_POLICY="interactive",
        OMP_NUM_THREADS="4",
        MUXRT_MEASURE_WORKER_STEPS="1",
    )
    with TemporaryDirectory(dir=args.package.resolve().parent) as work:
        work = Path(work)
        env["MUXRT_CACHE"] = str(work / "cache")
        pkg = work / "generator"
        shutil.copytree(args.package, pkg, copy_function=os.link)
        # The staged package can share immutable weights with other deployments.
        (pkg / "dflash_block.py").unlink()
        shutil.copyfile(args.decoder, pkg / "dflash_block.py")
        model = json.loads((pkg / "muxrt_model.json").read_text())["model"]
        front = stage_decision(work)
        deployment = dict(
            models=[
                dict(
                    path=str(pkg),
                    profile="dflash",
                    prewarm=False,
                    outside_pool_mib=1280,
                ),
                dict(path=str(front), prewarm=False, outside_pool_mib=768),
            ]
        )
        dep = work / "deployment.json"
        dep.write_text(json.dumps(deployment))
        cfg = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    str(root / "src/products/muxrt/tools/catalog.py"),
                    "--deployment",
                    str(dep),
                    "--python",
                    str(args.worker.resolve()),
                    "--step-slice-ms",
                    str(args.slice_ms),
                ],
                env=env,
            )
        )
        assert len(cfg["plans"]) == 2
        assert all(p.get("fixed_memory") is not None for p in cfg["plans"])
        devices = {tuple(p["compute"]) for p in cfg["plans"]}
        assert len(devices) == 1 and all(
            len(d) == 1 and d[0].startswith("cuda:") for d in devices
        )
        prompt = json.loads(args.panel.read_text().splitlines()[0])["input_ids"][0]
        background = dict(
            model=model,
            task="spec-generate",
            trace=True,
            input=dict(input_ids=prompt, max_new_tokens=args.tokens, stop_ids=[]),
        )
        foreground = dict(
            model="decision-probe",
            task="decision",
            priority=8,
            trace=True,
            input=dict(features=[0.0, 1.0]),
        )
        with (
            TemporaryDirectory() as ipc,
            measured_service(Path(ipc), cfg, env, binary=args.binary.resolve()) as (sock, controller_digest),
        ):
            reference = call(sock, dict(background, id="gen-warm"))
            assert "ok" in reference, reference.get("error")
            control = call(sock, dict(foreground, id="decision-warm"))
            assert control.get("ok") == 1, control
            rows = []
            with ThreadPoolExecutor(1) as pool:
                for i in range(args.repeats):
                    start = time.monotonic()
                    running = pool.submit(call, sock, dict(background, id=f"gen-{i}"))
                    time.sleep(0.085)
                    arrival_ms = 1000 * (time.monotonic() - start)
                    decision = call(sock, dict(foreground, id=f"decision-{i}"))
                    gen = running.result()
                    assert (
                        decision.get("ok") == 1
                        and gen["ok"]["token_ids"] == reference["ok"]["token_ids"]
                    )
                    turns = gen["trace"]
                    assert (
                        turns[0]["dispatch_us"]
                        < decision["trace"][0]["dispatch_us"]
                        < turns[-1]["finish_us"]
                    )
                    rows.append(
                        dict(
                            wait_ms=decision["first_dispatch_ms"],
                            generator_ms=gen["elapsed_ms"],
                            turn_ms=[r["ms"] for r in turns],
                            arrival_ms=arrival_ms,
                            worker_step_us=[
                                r["resources"]["worker_step_us"]
                                for r in turns
                                if "worker_step_us" in (r.get("resources") or {})
                            ],
                            total_ms=1000 * (time.monotonic() - start),
                        )
                    )
        assert all(r["worker_step_us"] for r in rows), "worker timings absent"

        result = dict(
            device=cfg["plans"][0]["compute"],
            package=model,
            decoder_sha256=hashlib.sha256(args.decoder.read_bytes()).hexdigest(),
            binary_sha256=controller_digest,
            manifest_sha256=hashlib.sha256(
                (pkg / "muxrt_model.json").read_bytes()
            ).hexdigest(),
            output_ids_sha256=hashlib.sha256(
                json.dumps(reference["ok"]["token_ids"], separators=(",", ":")).encode()
            ).hexdigest(),
            prompt_ids=prompt,
            output_tokens=args.tokens,
            arrival_offset_ms=85,
            slice_ms=args.slice_ms,
            fixed_grants=True,
            output_tokens_match_isolated=True,
            decision_matches_isolated=True,
            median_wait_ms=median(r["wait_ms"] for r in rows),
            median_generator_ms=median(r["generator_ms"] for r in rows),
            trials=rows,
        )
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
