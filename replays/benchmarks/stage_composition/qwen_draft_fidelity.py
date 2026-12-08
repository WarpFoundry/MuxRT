"""Exercise MTP graph, eager, batched and scoring paths via the public service."""

import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import serve


def cases(ids):
    for length, limit in ((1, 1), (9, 2), (93, 15), (250, 16), (256, 8), (512, 8)):
        tokens = (ids * (length // len(ids) + 1))[:length]
        yield f"text-{length}", "rsi-generate", dict(input_ids=[tokens], output_tokens=limit)
    yield "batch", "rsi-generate", dict(input_ids=[ids[:9], ids[:15]], output_tokens=7)
    yield "chat", "chat", dict(messages=[dict(role="user", content="Name a planet.")], max_tokens=12)
    yield "distribution", "rsi-score", dict(input_ids=ids, logits_span=[12, 20], k=128)


def replay(deployment, binary):
    with gzip.open(ROOT / "replays/evidence/mtp-decode/qwen35-08b/panel.jsonl.gz", "rt") as src:
        ids = json.loads(next(src))["input_ids"][0]
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        env = dict(os.environ, MUXRT_CACHE=str(folder / "cache"))
        config = json.loads(subprocess.check_output(
            [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", "--deployment", deployment], env=env))
        plan, = config["plans"]
        outputs = {}
        with serve(folder, config, env, binary=binary) as sock:
            for name, task, data in cases(ids):
                response = call(sock, dict(id=name, task=task, plan=plan["id"], input=data))
                if "ok" not in response:
                    raise ValueError((name, response))
                output = response["ok"]
                if task == "rsi-generate":
                    output = {k: output[k] for k in ("input_tokens", "output_tokens", "token_ids", "vocab_sha256")}
                outputs[name] = output
            state = call(sock, {"instances": True})["instances"][plan["id"]]["load_report"]
            return dict(outputs=outputs, bindings=state["stage_bindings"], grant=state["fixed_memory"]["reserved_mib"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deployment", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(replay(args.deployment, args.binary), separators=(",", ":")) + "\n")
