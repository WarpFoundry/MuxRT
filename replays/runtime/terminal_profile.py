"""Check real CUDA memory qualification and fixed readiness for infer-only workers."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import measured_service


def trial(root, mode, python, binary):
    entry = "terminal_profile_worker.py"
    shutil.copyfile(ROOT / "tests/fixtures" / entry, root / entry)
    target = dict(python_worker=entry, resident_mib={"$device": 512}, work_mib={"$device": 128},
                  session_mib={}, batch={"scale": 2}, memory_profile=dict(cases=[
                      dict(task="scale", inputs=[[1, 3]], steps=3),
                      dict(task="scale", inputs=[[2, 4], [-3, 7]]),
                  ]))
    manifest = dict(abi=1, model="terminal", tasks=["scale"], files=[entry], targets={"cuda": target})
    (root / "muxrt_model.json").write_text(json.dumps(manifest))
    deployment = dict(models=[dict(path=str(root), outside_pool_mib=192, prewarm=False)])
    log = root / "commands.jsonl"
    env = dict(os.environ, PROFILE_TEST_MODE=mode, PROFILE_TEST_COMMANDS=str(log),
               MUXRT_MODEL_PYTHON=str(python), MUXRT_CACHE=str(root / "cache"),
               MUXRT_CATALOG_TOOL=str(ROOT / "src/products/muxrt/tools/catalog.py"))
    with measured_service(root, deployment, env, binary=binary) as (socket, digest):
        plan, = call(socket, {"models": True})["plans"]
        reply = call(socket, dict(plan=plan, id="actual", task="scale", input=[4, -2], deadline_ms=45000))
        assert reply.get("ok") == [8, -4], reply
        instance = call(socket, {"instances": True})["instances"][plan]
        profile = instance["lifecycle"]["memory_profile"]
        case, paired = profile["cases"]
        assert paired["width"] == 2 and paired["executed_steps"] == 1
        assert profile["source"] == "measured" and case["executed_steps"] == 1
        grant = instance["load_report"]["fixed_memory"]
        assert grant["receipt"]["backed_bytes"] > 0 and instance["state"] == "ready"
    commands = defaultdict(list)
    for pid, op, job in map(json.loads, log.read_text().splitlines()):
        commands[pid].append([op, job])
    assert len(commands) == 2
    for ops in commands.values():
        assert [op for op, job in ops if job == "profile-0-0"] == ["infer"]
        assert [job for op, job in ops if op == "batch"] == [["profile-1-0", "profile-1-1"]]
        assert all(op not in ("open", "tick", "cancel") for op, _ in ops)
    live, = [ops for ops in commands.values() if ["infer", "actual"] in ops]
    assert live.index(["infer", "profile-0-0"]) < live.index(["fixed_ready", None]) < live.index(["infer", "actual"])
    return dict(mode=mode, controller_sha256=digest, output=reply["ok"], commands=commands,
                profile_case=case, batch_case=paired, fixed_memory=grant)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("worker", "binary", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    rows = []
    for mode in ("hello", "load"):
        with TemporaryDirectory() as path:
            rows.append(trial(Path(path), mode, args.worker.absolute(), args.binary.resolve()))
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
