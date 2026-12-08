"""Measure foreground decisions at staggered offsets from admission of real ASR requests."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from tests.benchmarks.decoder_contention.replay import stage_decision
from tests.integration.four_gpu_tasks import EVIDENCE, requests
from tests.integration.service import ROOT, call
from tests.runtime.package_checkpoints import serve


def run(package, args):
    _, speech, _, _ = requests(args.wav, json.loads((EVIDENCE / "reference.json").read_text()))
    urgent = dict(model="decision-probe", task="decision", trace=True, priority=8, input=dict(features=[0., 1.]))
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        dep = root / "deployment.json"
        dep.write_text(json.dumps(dict(models=[dict(path=str(package), outside_pool_mib=args.asr_outside_pool_mib),
                                                dict(path=str(stage_decision(root)), outside_pool_mib=768)])))
        env = dict(os.environ, MUXRT_COOPERATIVE_YIELD="1", MUXRT_POLICY="interactive", OMP_NUM_THREADS="4",
                   MUXRT_MODEL_PYTHON=str(args.worker.absolute()), HF_HUB_OFFLINE="1", MUXRT_CACHE=str(root / "cache"))
        cfg = json.loads(subprocess.check_output([sys.executable, ROOT / "products/muxrt/tools/catalog.py", "--deployment", dep,
                                                  "--step-slice-ms", "42"], env=env))
        with serve(root, cfg, env, binary=args.binary.resolve()) as sock:
            audio = call(sock, dict(speech, id="warm"))["ok"]
            expected = call(sock, dict(urgent, id="warm-peer"))["ok"]
            offsets = args.offset_ms
            samples = []
            for iteration in range(args.repeats):
                for delay in offsets if iteration % 2 == 0 else reversed(offsets):
                    with socket.socket(socket.AF_UNIX) as client:
                        client.settimeout(20)
                        client.connect(str(sock))
                        request = dict(submit=dict(speech, id=f"speech-{iteration}-{delay}"))
                        client.sendall(json.dumps(request).encode() + b"\n")
                        with client.makefile() as source:
                            assert json.loads(source.readline())["accepted"]
                            origin = monotonic()
                            sleep(delay / 1000)
                            begin = monotonic()
                            decision = call(sock, dict(urgent, id=f"decision-{iteration}-{delay}"))
                            latency = 1000 * (monotonic() - begin)
                            response = json.loads(source.readline())
                    assert response["ok"] == audio and decision["ok"] == expected
                    tick, = decision["trace"]
                    turns = [(t["phase"], t["dispatch_us"], t["finish_us"]) for t in response["trace"]]
                    samples.append(dict(offset_ms=delay, repeat=iteration, submitted_after_ack_ms=(begin-origin)*1000,
                                        decision_wall_ms=latency, decision_queue_ms=decision["first_dispatch_ms"],
                                        decision_dispatch_us=tick["dispatch_us"], decision_finish_us=tick["finish_us"],
                                        audio_service_ms=response["elapsed_ms"], speech_turns=turns))
            state = call(sock, {"instances": True})["instances"][response["plan"]]["load_report"]
            return dict(samples=samples, audio=audio, decision=expected, bindings=state["stage_bindings"],
                        fixed=state["fixed_memory"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("whole", "split", "wav", "worker", "binary", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--offset-ms", type=int, nargs="+", default=[1, 5, 3, 7, 2, 6, 4, 8])
    parser.add_argument("--asr-outside-pool-mib", type=int, default=224)
    args = parser.parse_args()
    if min(args.offset_ms) < 0:
        parser.error("--offset-ms requires nonnegative delays")
    trials = []
    for name in ("whole", "split", "split", "whole"):
        result = run(getattr(args, name).resolve(), args)
        if trials:
            for key in ("audio", "decision"):
                assert result[key] == trials[0][key]
            assert result["fixed"]["reserved_mib"] == trials[0]["fixed"]["reserved_mib"]
        trials.append(dict(arm=name, **result))
    args.output.write_text(json.dumps(trials, indent=2) + "\n")
