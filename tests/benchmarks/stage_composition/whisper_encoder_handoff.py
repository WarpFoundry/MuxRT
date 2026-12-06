"""Admit a real CUDA decision during a real Whisper encoding turn."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory

from tests.benchmarks.decoder_contention.replay import stage_decision
from tests.integration.four_gpu_tasks import EVIDENCE, requests
from tests.integration.service import ROOT, call
from tests.runtime.delayed_worker_reply import wait_file
from tests.runtime.package_checkpoints import serve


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
                   MUXRT_CATALOG_TOOL=str(ROOT / "tools/catalog.py"), OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1")
        catalog = json.loads(subprocess.check_output([sys.executable, ROOT / "tools/catalog.py",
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "split", "wav", "worker", "binary", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--control-phase", default="asr_encode", help="expected first cooperative boundary of the control")
    parser.add_argument("--split-phase", default="asr_encoder_layers", help="expected first cooperative boundary of the candidate")
    args = parser.parse_args()
    evidence = {key: trial(getattr(args, key).resolve(), args.wav, args.worker.absolute(), args.binary.resolve())
                for key in ("control", "split")}
    assert evidence["control"]["speech"] == evidence["split"]["speech"]
    for key, phase in (("control", args.control_phase), ("split", args.split_phase)):
        expected = [phase, "forward"]
        if phase != "asr_encode":
            expected.append("asr_encode")
        assert [t[2] for t in evidence[key]["turns"][:len(expected)]] == expected, evidence[key]["turns"][:3]
    args.output.write_text(json.dumps(evidence, indent=2) + "\n")
