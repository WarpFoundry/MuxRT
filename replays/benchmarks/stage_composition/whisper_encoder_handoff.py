"""Admit a real CUDA decision during a real Whisper encoding turn."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory

from replays.benchmarks.decoder_contention.replay import stage_decision
from tests.harness.four_gpu_tasks import EVIDENCE, requests
from tests.harness.service import ROOT, call
from tests.runtime.delayed_worker_reply import wait_file
from tests.harness.package_checkpoints import serve


def trial(source, wav, worker, binary):
    _, audio, _, _ = requests(wav, json.loads((EVIDENCE / "reference.json").read_text()))
    urgent = dict(model="decision-probe", task="decision", priority=8, trace=True, input=dict(features=[0., 1.]))
    with TemporaryDirectory(dir=source.parent) as folder:
        root = Path(folder)
        package = root / "asr"
        shutil.copytree(source, package, copy_function=os.link)
        manifest = package / "muxrt_model.json"
        spec = json.loads(manifest.read_text())
        script = "worker/whisper_encoder_gate.py"
        shutil.copyfile(Path(__file__).with_name("whisper_encoder_gate.py"), package / script)
        spec["files"].append(script)
        spec["targets"]["cuda"]["python_worker"] = script
        manifest.unlink()
        manifest.write_text(json.dumps(spec))
        dep = root / "deployment.json"
        dep.write_text(json.dumps(dict(models=[
            dict(path=str(package), outside_pool_mib=spec["targets"]["cuda"].get("outside_pool_mib", 224)), dict(path=str(stage_decision(root)), outside_pool_mib=768)])))
        env = dict(os.environ, MUXRT_TEST_ENCODER_GATE=str(root), MUXRT_COOPERATIVE_YIELD="1",
                   MUXRT_POLICY="interactive", MUXRT_MODEL_PYTHON=str(worker), MUXRT_CACHE=str(root / "cache"),
                   MUXRT_CATALOG_TOOL=str(ROOT / "src/products/muxrt/tools/catalog.py"), OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1")
        catalog = json.loads(subprocess.check_output([sys.executable, ROOT / "src/products/muxrt/tools/catalog.py",
            "--deployment", dep, "--step-slice-ms", "42"], env=env))
        with serve(root, catalog, env, binary=binary) as sock, ThreadPoolExecutor(1) as pool:
            reference = call(sock, dict(audio, id="warm-asr"))["ok"]
            expected = call(sock, dict(urgent, id="warm-decision"))["ok"]
            (root / "armed").touch()
            pending = pool.submit(call, sock, dict(audio, id="asr"))
            wait_file(root / "entered", 15)
            with socket.socket(socket.AF_UNIX) as client:
                client.settimeout(20)
                client.connect(str(sock))
                client.sendall(json.dumps(dict(submit=dict(urgent, id="decision"))).encode() + b"\n")
                with client.makefile() as stream:
                    assert json.loads(stream.readline())["accepted"]
                    (root / "admitted").touch()
                    decision = json.loads(stream.readline())
            speech = pending.result()
            assert speech["ok"] == reference and decision["ok"] == expected
            turns = sorted(((row["dispatch_us"], row["finish_us"], row["phase"])
                            for result in (speech, decision) for row in result["trace"]))
            assert all(a[1] <= b[0] for a, b in zip(turns, turns[1:]))
            order = [t[2] for t in turns]
            assert order.index("forward") < order.index("asr_decode")
            return dict(decision=expected, speech=reference, turns=turns, decision_wait_ms=decision["first_dispatch_ms"])


def sdk_replay(source, wav, worker, sdk, reference):
    _, audio, _, _ = requests(wav, json.loads((EVIDENCE / "reference.json").read_text()))
    with TemporaryDirectory() as folder:
        root = Path(folder)
        deployment = root / "deployment.json"
        deployment.write_text(json.dumps(dict(models=[dict(path=str(source.resolve()))])))
        hint = root / "yield"
        hint.write_bytes(b"\1")
        env = dict(os.environ, MUXRT_MODEL_PYTHON=str(worker.absolute()), MUXRT_CACHE=str(root / "cache"),
                   MUXRT_WORKER_YIELD_PAGE=str(hint), MUXRT_CATALOG_TOOL=str(ROOT / "src/products/muxrt/tools/catalog.py"))
        catalog = root / "catalog.json"
        catalog.write_bytes(subprocess.check_output([sys.executable, ROOT / "src/products/muxrt/tools/catalog.py",
                            "--deployment", deployment, "--step-slice-ms", "42"], env=env))
        plan, = json.loads(catalog.read_bytes())["plans"]
        job = dict(audio, id="sdk", plan=plan["id"], trace=True)
        raw = subprocess.check_output([sdk.resolve(), catalog, plan["id"], "--reuse"],
                                      input=json.dumps(job) + "\n", text=True, env=env)
        result = json.loads(raw)
        assert result["ok"] == reference
        phases = [turn["phase"] for turn in result["trace"]]
        assert phases[0].startswith("asr_") and "asr_encode" in phases
        slots = plan["stage_composition"]["stages"]
        resolved = {stage: {slot: spec["provider"] for slot, spec in items.items()} for stage, items in slots.items()}
        return dict(binary_sha256=sha256(sdk.read_bytes()).hexdigest(), plan=plan["id"],
                    resolved_bindings=resolved, phases=phases, output=result["ok"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "split", "wav", "worker", "binary", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--control-phase", default="asr_encode", help="expected first cooperative boundary of the control")
    parser.add_argument("--split-phase", default="asr_encoder_layers", help="expected first cooperative boundary of the candidate")
    parser.add_argument("--sdk", type=Path, help="replay each original package with an asserted offline yield hint")
    args = parser.parse_args()
    evidence = {key: trial(getattr(args, key).resolve(), args.wav, args.worker.absolute(), args.binary.resolve())
                for key in ("control", "split")}
    assert evidence["control"]["speech"] == evidence["split"]["speech"]
    for key, phase in (("control", args.control_phase), ("split", args.split_phase)):
        expected = [phase, "forward"]
        if phase != "asr_encode":
            expected.append("asr_encode")
        assert [t[2] for t in evidence[key]["turns"][:len(expected)]] == expected, evidence[key]["turns"][:3]
        if args.sdk:
            sdk = sdk_replay(getattr(args, key), args.wav, args.worker, args.sdk, evidence[key]["speech"])
            assert sdk["phases"][0] == phase
            evidence[key]["sdk"] = sdk
    args.output.write_text(json.dumps(evidence, indent=2) + "\n")
