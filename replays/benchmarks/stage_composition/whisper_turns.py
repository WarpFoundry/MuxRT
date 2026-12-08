"""Compare two Whisper decoder providers through fixed-grant service instances."""

import argparse
import base64
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import wave

from tests.harness.four_gpu_tasks import EVIDENCE, requests
from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import serve


def replay(packages, wav, binary, worker, outside_pool_mib=192):
    reference = json.loads((EVIDENCE / "reference.json").read_text())
    _, speech, _, _ = requests(wav, reference)
    with wave.open(str(wav)) as src:
        pcm = src.readframes(src.getnframes())
    cases = [
        ("full", pcm, "en", 96),
        ("silence", bytes(32000), "en", 12),
        ("first-second", pcm[:32000], "en", 8),
        ("different-prefix", pcm[:128000], "fr", 12),
        ("one-token", pcm, "en", 1),
        ("30s", (pcm * (960000 // len(pcm) + 1))[:960000], "en", 96),
        ("full-repeat", pcm, "en", 96),
    ]
    arms = {}
    for label, package in packages.items():
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = dict(os.environ, MUXRT_MODEL_PYTHON=str(worker), MUXRT_CACHE=str(root / "cache"),
                       MUXRT_CATALOG_TOOL=str(ROOT / "src/products/muxrt/tools/catalog.py"))
            deployment = root / "deployment.json"
            deployment.write_text(json.dumps(dict(models=[dict(path=str(package), outside_pool_mib=outside_pool_mib, prewarm=False)])))
            cfg = json.loads(subprocess.check_output(
                [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", "--deployment", deployment, "--step-slice-ms", "42"],
                env=env))
            outputs, widths = {}, {}
            with serve(root, cfg, env, binary=binary) as sock:
                for name, data, language, limit in cases:
                    payload = dict(speech["input"], pcm_s16le=base64.b64encode(data).decode(),
                                   language=language, max_tokens=limit)
                    reply = call(sock, dict(speech, id=name, input=payload))
                    assert "ok" in reply, (label, name, reply)
                    outputs[name] = reply["ok"]
                    widths[name] = [turn["tokens"] for turn in reply["trace"] if turn["tokens"]]
                    assert sum(widths[name]) == len(outputs[name]["token_ids"])
                state = call(sock, {"instances": True})["instances"][reply["plan"]]
                report = state["load_report"]
                declared = json.loads((package / "muxrt_model.json").read_text())["targets"]["cuda"]
                limit = declared["worker_options"].get("decoder_turn_steps", 1)
                selected = declared["stage_composition"]["stages"]["decode"].get("turn", {})
                assert report["stage_bindings"]["decode"].get("turn") == selected.get("provider")
                assert all(t <= limit for turns in widths.values() for t in turns)
                if limit > 1:
                    assert max(widths["full"]) > 1
                probes = report.get("plugin_warmups", {})
                selected = report["stage_bindings"]["decode"].get("tokens")
                if selected is not None:
                    assert probes[selected]["ready"]
                arms[label] = dict(plugin_warmups=probes, outputs=outputs, widths=widths, stages=report["stage_bindings"],
                                   fixed=report["fixed_memory"])
    control, bounded = arms["control"], arms["bounded"]
    assert control["outputs"] == bounded["outputs"]
    assert control["fixed"]["reserved_mib"] == bounded["fixed"]["reserved_mib"]
    full = bounded["outputs"]["full"]
    assert full == bounded["outputs"]["full-repeat"] and full["text"] == reference["asr"]["transcript"]
    return arms


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "bounded", "wav", "binary", "worker", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--asr-outside-pool-mib", type=int, default=192)
    args = parser.parse_args()
    result = replay(dict(control=args.control.resolve(), bounded=args.bounded.resolve()), args.wav,
                    args.binary.resolve(), args.worker.absolute(), args.asr_outside_pool_mib)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
