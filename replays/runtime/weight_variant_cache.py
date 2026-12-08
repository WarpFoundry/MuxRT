"""Check paged state isolation with existing weight-only, MLP-pruned and combined artifacts."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call


def catalog(args, variant, fmt):
    command = [
        sys.executable,
        ROOT / "src/products/muxrt/tools/catalog.py",
        args.base,
        "--python",
        args.python,
        "--gpu-only",
        "--context",
        "128",
        "--chunk",
        "12",
        "--kv-page-tokens",
        "8",
        "--kv-format",
        fmt,
        "--kv-pool-mib",
        "16",
        "--prefix-cache-mib",
        "256",
        "--prefix-share-scope",
        "weight-test",
    ]
    if variant:
        command.extend(["--variant", variant])
    cfg = json.loads(subprocess.check_output(command))
    (plan,) = cfg["plans"]
    # Allow two independent GPU workers to coexist by streaming part of each weight set.
    (device,) = plan["compute"]
    old = plan["options"]["keep_mib"]
    plan["options"]["keep_mib"] = min(old, 3000)
    plan["resident_mib"][device] -= old - plan["options"]["keep_mib"]
    return cfg


def job(name, plan, tokens, share):
    data = {"input_ids": tokens, "select_ids": [17, 18, 19, 20, 21, 22, 23, 24]}
    if share:
        data["prefix_share_scope"] = "weight-test"
    return {
        "id": name,
        "model": plan["model"],
        "plan": plan["id"],
        "task": "next-token",
        "input": data,
        "trace": True,
    }


def replay(args, root, variant, fmt):
    cfg = catalog(args, None, fmt)
    base = cfg["plans"][0]
    (candidate,) = catalog(args, variant, fmt)["plans"]
    cfg["plans"].append(candidate)
    tokens = [42 + 13 * i % 709 for i in range(63)]
    branch = tokens[:53] + [480, 481, 482, 483, 484, 485]
    with serve(root, cfg, os.environ.copy()) as sock:

        def submit(name, plan, seq, share):
            res = call(sock, job(name, plan, seq, share))
            assert "ok" in res, res.get("error", res)
            return res["ok"], res["trace"][0]["resources"]

        submit("base-seed", base, tokens, True)
        control, reused = submit("base-branch", base, branch, True)
        _, first = submit("variant-seed", candidate, tokens, True)
        restored, same = submit("variant-branch", candidate, branch, True)
        cold, _ = submit("independent", candidate, branch, False)
        assert first["prefix_hit_tokens"] == 0 and reused["prefix_hit_tokens"] > 0
        assert same["prefix_hit_tokens"] > 0 and restored == cold
        device = candidate["compute"][0]
        instances = call(sock, {"instances": True})["instances"]
        blocks = [
            instances[p["id"]]["load_report"]["memory_by_domain"][device][
                "page_bytes_per_block"
            ]
            for p in (base, candidate)
        ]
        assert (
            blocks[0] == blocks[1]
            and first["kv_pages"]["allocated_bytes"] == 2 * blocks[1]
        )

    request = job("move", candidate, branch, False)
    del request["plan"]
    request_file = root / "request.json"
    request_file.write_text(json.dumps(request))

    def relocate(target, flag):
        return json.loads(
            subprocess.check_output(
                [
                    ROOT / "target/release/examples/relocate",
                    root / "catalog.json",
                    candidate["id"],
                    target["id"],
                    request_file,
                    flag,
                ],
                text=True,
                timeout=180,
            )
        )

    compatible = relocate(candidate, "--check-staging")
    incompatible = relocate(base, "--check-snapshot-refusal")
    assert (
        compatible["equal"] and compatible["output"] == cold and incompatible["equal"]
    )
    return {
        "variant_recipe": json.loads((variant / "variant.json").read_text())["recipe"],
        "device": device,
        "format": fmt,
        "base_plan": base["id"],
        "variant_plan": candidate["id"],
        "base_block_bytes": blocks[0],
        "variant_block_bytes": blocks[1],
        "first_12_tokens_allocated_bytes": first["kv_pages"]["allocated_bytes"],
        "first_variant_hit_tokens": first["prefix_hit_tokens"],
        "subsequent_hit_tokens": same["prefix_hit_tokens"],
        "shared_equals_private": restored == cold,
        "restored_equals_cold": compatible["output"] == cold,
        "snapshot_bytes": compatible["transfer"]["snapshot"]["bytes"],
        "cross_weight_snapshot_refusal": incompatible["snapshot_refusal"],
        "base_logp": control["logp"],
        "variant_logp": cold["logp"],
        "max_abs_logp_delta_vs_base": max(
            abs(a - b) for a, b in zip(control["logp"], cold["logp"], strict=True)
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "weight_only", "mlp_only", "combined", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--python", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows = {}
        for label, variant, fmt in [
            ("weight_only", args.weight_only, "native"),
            ("mlp_only", args.mlp_only, "native"),
            ("weight_mlp_kv", args.combined, "int8-token-head"),
        ]:
            recipe = json.loads((variant / "variant.json").read_text())["recipe"]
            expected_dtype = "bf16" if label == "mlp_only" else "int8-per-row"
            assert recipe["dtype"] == expected_dtype
            assert (recipe["retained_fraction"] < 1) == (label != "weight_only")
            rows[label] = replay(args, root, variant, fmt)
            print(label, "passed", flush=True)
        args.output.write_text(json.dumps(rows, indent=2) + "\n")
