"""Recompute the packaged choice and optionally replay the deployed first IDs."""
import json
from pathlib import Path
import subprocess
import sys

from axonmill.compilers import prefix, restore_decoder, text_assets

root = Path(__file__).resolve().parent
host, tool, *args = map(Path, sys.argv[1:])
texts = json.loads((root/"texts.json").read_bytes())
for name, ck in zip(("smol", "qwen"), args[:2], strict=True):
    cases = text_assets.check_cases(ck, texts, 640)
    hashes = list(map(prefix.graph_digest, cases))
    selection = restore_decoder.Selection(root/name, host, tool)
    policy = json.loads(selection.records["policy"])
    assert policy["check_cases_sha256"] == prefix.graph_digest(hashes)
    winner = policy["selected"]
    for index in (0, 1):
        report = json.loads(selection.records[f"run-{index}"])
        assert report["check_cases"] == hashes
        predictions = report["first_tokens"]
        assert predictions[winner] == predictions["original"]
        print(name, index, winner, len(predictions), "changed",
              [k for k, v in predictions.items() if v != predictions["original"]])
    if len(args) > 2:
        bundle = args[2]/name
        assert json.loads((bundle/"sources.json").read_bytes()) == selection.receipt
        requests = [dict(id=str(i), model="graph", task="forward", input=dict(case, max_new_tokens=1))
                    for i, case in enumerate(cases)]
        payload = "".join(json.dumps(req)+"\n" for req in requests)
        out = subprocess.check_output([bundle/"bin/muxrt", "stream", bundle/"deploy.json", "--reuse"],
                                      text=True, input=payload, timeout=120)
        assert [json.loads(row)["ok"]["token_ids"] for row in out.splitlines()] == [
            [i] for i in predictions[winner]]
        print(name, "deployed predictions verified", len(cases))
