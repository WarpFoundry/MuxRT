"""Replay the local DFlash deployment in two allocator modes using the same graph probe."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from tests.runtime.package_checkpoints import serve
from tests.integration.service import ROOT, call


def replay(catalog, case):
    cfg = json.loads(catalog.read_text())
    (target,) = cfg["plans"]
    linear = ROOT / "tests/fixtures/linear"
    fixture = json.loads((linear / "catalog.json").read_text())
    (peer,) = fixture["plans"]
    peer["options"]["weights"] = str(linear / "weights.json")
    cfg["plugins"]["projector"] = {"program": "python3", "args": [str(linear / "worker.py")]}
    cfg["plans"].append(peer)
    job = json.loads((linear / "requests.jsonl").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        with serve(Path(tmp), cfg, os.environ.copy()) as sock:
            def peer_result():
                result = call(sock, job)["ok"]
                instances = call(sock, {"instances": True})["instances"]
                return result, instances[peer["id"]]["host_cpu"]["pid"]

            before = peer_result()
            start = subprocess.run(
                [ROOT / "target/release/muxrt", "start", sock, target["id"]],
                capture_output=True, text=True, timeout=320,
            )
            assert peer_result() == before
            state = call(sock, {"instances": True})["instances"][target["id"]]
            if start.returncode:
                reason = state["lifecycle"]["prewarm"]["error"]
                assert "dflash" in reason and state["state"] != "ready", state
                assert state["load_report"] is None
                gpu = target["compute"][0]
                domain = call(sock, {"resources": True})["domains"][gpu]
                assert domain["reserved_mib"] == 0, domain
                return {"ready": False, "reason": reason, "peer_survived": True, "reserved_mib_after_failure": 0}
            receipt = state["load_report"]["plugin_warmups"]["dflash"]
            assert receipt["ready"] and receipt["neural_rounds"] > 0
            reply = call(sock, {"id": "after-start", "plan": target["id"], "task": "generate",
                                "input": {"ids": case["ids"]}})
            assert reply["ok"]["generated"] == case["expected_ids"]
            return {"ready": True, "probe": receipt, "user_tokens_match": True, "peer_survived": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixed", "compat", "case", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    case = json.loads(args.case.read_text())
    results = {mode: replay(getattr(args, mode), case) for mode in ("fixed", "compat")}
    assert results["compat"]["ready"], results
    args.output.write_text(json.dumps(results, indent=2) + "\n")
