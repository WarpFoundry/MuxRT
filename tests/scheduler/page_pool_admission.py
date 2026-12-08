"""Check the minimum page group and route a real token array across two GPU plans."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from tests.runtime.package_checkpoints import serve
from tests.integration.service import ROOT, call, chat


def replay(model, python, root):
    def catalog(mib, *flags, ok=True):
        command = [
            sys.executable,
            ROOT / "products/muxrt/tools/catalog.py",
            model,
            "--python",
            python,
            "--context",
            "256",
            "--chunk",
            "64",
            "--kv-page-tokens",
            "64",
            "--kv-pool-mib",
            str(mib),
            *flags,
        ]
        proc = subprocess.run(
            command, check=False, capture_output=True, text=True, timeout=60
        )
        if ok:
            proc.check_returncode()
            return json.loads(proc.stdout)
        assert proc.returncode and "pool ceiling" in proc.stderr, proc
        return proc.stderr.splitlines()[-1]

    rejected = catalog(1, "--gpu-only", ok=False)
    assert "2097152 bytes" in rejected
    int8_rejected = catalog(1, "--gpu-only", "--kv-format", "int8-token-head", ok=False)
    assert "1064960 bytes" in int8_rejected
    mixed = catalog(1, "--gpu-layers", "4")
    assert sorted(len(p["compute"]) for p in mixed["plans"]) == [1, 2]
    assert any(p["compute"] == ["cpu:0"] for p in mixed["plans"])
    assert any("2097152 bytes" in s for s in mixed["device_probe_errors"].values())
    config = catalog(2, "--gpu-only", "--kv-initial-mib", "0")
    (short,) = config["plans"]
    (wide,) = catalog(4, "--gpu-only")["plans"]
    assert short["input_max_items"]["next-token"]["/input_ids"] == 64
    assert wide["input_max_items"]["next-token"]["/input_ids"] == 128
    # Two deployments of the same checkpoint on the same queue.
    wide.update(id=wide["id"] + "-wide")
    config["plans"].append(wide)
    # Keep both profiles resident so an input refusal can be tested independently of eviction.
    for plan in config["plans"]:
        domain = plan["compute"][0]
        plan["resident_mib"][domain] -= plan["options"]["keep_mib"] - 2048
        plan["options"]["keep_mib"] = 2048
    tokens = [20 + (i * 19) % 400 for i in range(129)]

    def job(name, count, plan=None):
        data = {
            "id": name,
            "task": "next-token",
            "model": short["model"],
            "input": {"input_ids": tokens[:count], "select_ids": [17, 18, 19]},
            "trace": True,
        }
        if plan:
            data["plan"] = plan["id"]
        return data

    with serve(root, config, os.environ.copy()) as sock:
        inventory = call(sock, {"models": True})["plans"]
        assert inventory[short["id"]]["input_max_items"] == short["input_max_items"]

        def states():
            return {
                key: p["state"]
                for key, p in call(sock, {"instances": True})["instances"].items()
            }

        refusal = call(sock, job("pin-too-long", 65, short))
        assert "at most 64 items" in refusal["error"] and set(states().values()) == {
            "unloaded"
        }
        exact = call(sock, job("boundary", 64, short))
        assert "ok" in exact, exact.get("error")
        backing = exact["trace"][-1]["resources"]["kv_pages"]["allocated_bytes"]
        assert backing == 2097152, backing
        messages = chat("rendered", " hello" * 65, 1)
        messages["model"] = short["model"]
        pinned_chat = call(sock, dict(messages, id="fixed-chat", plan=short["id"]))
        assert pinned_chat["error_kind"] == "plan_input_mismatch", pinned_chat
        chat_auto = call(sock, messages)
        assert chat_auto.get("plan") == wide["id"], chat_auto
        attempts = [[row["phase"], row["plan"]] for row in chat_auto["trace"]]
        assert attempts[0] == ["open_declined", short["id"]], attempts
        assert all(row[1] == wide["id"] for row in attempts[1:])
        chat_ref = call(sock, dict(messages, id="chat-reference", plan=wide["id"]))
        assert chat_auto["ok"] == chat_ref["ok"]
        bad = call(sock, dict(messages, id="invalid-chat", input={"temperature": 1}))
        assert bad["error_kind"] == "invalid_request", bad
        auto = call(sock, job("automatic", 65))
        assert auto.get("plan") == wide["id"], auto.get("error")
        control = call(sock, job("control", 65, wide))
        assert control["ok"] == auto["ok"]
        neither = call(sock, job("both-too-short", 129))
        assert all(f"at most {n} items" in neither["error"] for n in (64, 128))
    catalog_path = root / "catalog.json"
    sdk = ROOT / "target/release/examples/stream_input"
    sdk_bad = subprocess.run(
        [sdk, catalog_path, short["id"]],
        input=json.dumps(job("sdk-bad", 65)) + "\n",
        text=True,
        capture_output=True,
        check=False,
        timeout=120,
    )
    assert sdk_bad.returncode and "at most 64 items" in sdk_bad.stderr
    request = root / "request.json"
    request.write_text(json.dumps(job("migrate", 65)))
    moved = json.loads(
        subprocess.check_output(
            [
                ROOT / "target/release/examples/relocate",
                catalog_path,
                wide["id"],
                short["id"],
                request,
                "--check-input-refusal",
            ],
            text=True,
            timeout=120,
        )
    )
    assert moved["equal"] and "at most 64 items" in moved["input_refusal"]
    return {
        "device": short["compute"],
        "bf16_floor": rejected,
        "int8_floor": int8_rejected,
        "eligible_at_1_mib": [p["compute"] for p in mixed["plans"]],
        "rejected_while_cold": refusal["error"],
        "backing_at_exact_limit_bytes": backing,
        "wide_plan": auto["plan"],
        "templated_chat": {
            "pinned_error": pinned_chat["error"],
            "attempts": attempts,
            "output": chat_auto["ok"],
            "matches_reference": True,
            "invalid_request": bad["error"],
        },
        "logp": auto["ok"]["logp"],
        "equals_pinned_reference": True,
        "no_route": neither["error"],
        "sdk_relocation": moved,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "python", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        report = replay(args.model.resolve(), args.python.resolve(), Path(tmp))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
