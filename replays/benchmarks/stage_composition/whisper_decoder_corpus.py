"""Replay a pinned LibriSpeech validation shard through two Whisper implementations."""

import argparse
import base64
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import measured_service


def load_audio(path):
    import duckdb

    if sha256(path.read_bytes()).hexdigest() != "4e69a06fa5edc90921e5e7e39a7084881f8b3ed9c805c574f4f39c6fde27c603":
        raise ValueError("expected the frozen LibriSpeech clean validation shard")
    rows = duckdb.sql("select id, audio.bytes from read_parquet(?) order by id", params=[str(path)]).fetchall()
    cases, excluded = [], []
    for ident, content in rows:
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ar", "16000", "-ac", "1",
                              "-f", "s16le", "pipe:1"], input=content, capture_output=True, check=True).stdout
        if len(pcm) > 30 * 32000:
            excluded.append(ident)
            continue
        cases.append((ident, dict(language="en", sample_rate=16000, max_tokens=224,
                                  pcm_s16le=base64.b64encode(pcm).decode())))
    return cases, excluded


def replay(package, worker, binary, cases, outside_pool_mib):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        env = dict(os.environ, MUXRT_MODEL_PYTHON=str(worker), MUXRT_CACHE=str(root / "cache"))
        deployment = root / "deployment.json"
        model = dict(path=str(package), prewarm=False)
        if outside_pool_mib is not None:
            model["outside_pool_mib"] = outside_pool_mib
        deployment.write_text(json.dumps(dict(models=[model])))
        cmd = [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", "--deployment", deployment, "--step-slice-ms", "42"]
        config = json.loads(subprocess.check_output(cmd, env=env))
        (plan,) = config["plans"]
        with measured_service(root, config, env, binary=binary) as (sock, controller_digest):
            def infer(ident, data):
                start = perf_counter_ns()
                reply = call(sock, dict(id=ident, plan=plan["id"], task="asr", input=data))
                duration = (perf_counter_ns() - start) / 1e6
                assert "ok" in reply, reply
                return reply["ok"], duration

            infer("warm", cases[0][1])
            rows = []
            for ident, data in cases:
                output, duration = infer(ident, data)
                rows.append(dict(id=ident, tokens=len(output["token_ids"]), reason=output["finish_reason"],
                                 output_sha256=sha256(json.dumps(output, sort_keys=True).encode()).hexdigest(),
                                 latency_ms=duration))
            state = call(sock, {"instances": True})["instances"][plan["id"]]["load_report"]
            return dict(controller_sha256=controller_digest, plan=plan["id"], stages=state["stage_bindings"], grant=state["fixed_memory"]["reserved_mib"],
                        rows=rows, median_ms=median(r["latency_ms"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("shard", "control", "graph", "worker", "binary", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--asr-outside-pool-mib", type=int)
    args = parser.parse_args()
    cases, excluded = load_audio(args.shard)
    groups = {"control": [], "graph": []}
    order = ["control", "graph", "graph", "control"]
    for label in order:
        groups[label].append(replay(getattr(args, label).resolve(), args.worker.absolute(), args.binary.resolve(), cases,
                                    args.asr_outside_pool_mib))
    reference = groups["control"][0]
    for runs in groups.values():
        for run in runs:
            assert run["grant"] == reference["grant"]
            assert [(r["id"], r["output_sha256"]) for r in run["rows"]] == [
                (r["id"], r["output_sha256"]) for r in reference["rows"]]
    with gzip.open(args.output, "wt") as dst:
        json.dump(dict(excluded_over_30s=excluded, order=order, groups=groups), dst)
