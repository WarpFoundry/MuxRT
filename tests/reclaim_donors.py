"""Compare two real CUDA weight loaders, then require both to fund one diffusion step."""

import argparse
from array import array
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from package_checkpoints import job as guided_request, serve
from service import ROOT, call


def packages(root, python):
    sys.path.insert(0, str(ROOT / "plugins"))
    from runtime.model_package import definition

    packed = root / "packed"
    shutil.copytree(ROOT / "tests/models/packed_lookup", packed)
    src = packed / "edge_model.py"
    data = bytes(range(256)) * 512
    (packed / "table.bin").write_bytes(data)
    dense = root / "dense"
    dense.mkdir()
    shutil.copyfile(src, dense / "path_score.py")
    values = array(
        "i", ((-7, 0, 3, 9)[(b >> shift) & 3] for b in data for shift in (0, 2, 4, 6))
    )
    assert values.itemsize == 4
    (dense / "table.i32").write_bytes(values.tobytes())
    (dense / "load.py").write_text("""import torch
from .path_score import PathScore

def load(context):
    raw = bytearray((context["root"] / "table.i32").read_bytes())
    def materialize(name):
        return torch.frombuffer(raw, dtype=torch.int32).to("cuda")
    weights = context["provider"]["checkpoint_weights"]({"lookup":len(raw)}, materialize, max_live=1)
    return PathScore(weights)
""")
    spec = dict(
        definition(src.read_text()),
        model="dense-lookup",
        entrypoint="load:load",
        files=["path_score.py", "load.py", "table.i32"],
    )
    (dense / "edge_model.json").write_text(json.dumps(spec))
    cfg = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                ROOT / "tools/catalog.py",
                packed,
                dense,
                ROOT / "examples/latent_denoiser",
                "--gpu-only",
                "--python",
                python,
            ]
        )
    )
    return cfg


def run(root, catalog, deficit, policy):
    cfg = deepcopy(catalog)
    first, second, target = cfg["plans"]
    # Use a single-request foreground plan with its declared 32 MiB workspace.
    target.pop("step_batch")
    target.pop("batch_work_mib")
    donors = [first, second]
    (domain,) = first["compute"]
    total = sum(p["resident_mib"][domain] for p in cfg["plans"])
    cfg["devices"][domain] = (
        total + target["session_mib"][domain] + target["work_mib"][domain] - deficit
    )
    with serve(
        root,
        cfg,
        os.environ | {"EDGE_CACHE": str(root / "cache"), "EDGE_POLICY": policy},
    ) as sock:
        control = call(sock, dict(guided_request("reference"), task="sample-latent"))[
            "ok"
        ]

        def lookup(plan, ident):
            r = call(
                sock,
                dict(
                    id=ident,
                    plan=plan["id"],
                    task="score-path",
                    trace=True,
                    input={"indices": [124083, 874, 524287, 301, 247]},
                ),
            )
            assert r.get("ok") == {"score": -2}, r.get("error")
            return r["trace"][-1]["resources"]

        rates = {}
        for p in donors:
            metrics = lookup(p, "load-" + p["model"])
            rates[p["model"]] = metrics["reclaim_reload_ms_per_mib"][domain]
            assert metrics["reclaimable_mib"][domain] == 2
        by_cost = sorted(donors, key=lambda p: rates[p["model"]])
        assert rates[by_cost[0]["model"]] < rates[by_cost[1]["model"]]
        # Make the more expensive worker the least recently used in this very run.
        for p in reversed(by_cost):
            lookup(p, "touch-" + p["model"])
        guided = guided_request("press")
        opened = call(sock, guided)
        assert opened.get("partial") == {"completed_noise_steps": 1}, opened.get(
            "error"
        )
        owners = call(sock, {"resources": True})["owners"]
        instances = call(sock, {"instances": True})["instances"]
        trim = {}
        for p in donors:
            resident = next(
                o for o in owners if o["kind"] == "resident" and o["plan"] == p["id"]
            )
            life = instances[p["id"]]["lifecycle"]
            assert "last_unload" not in life
            if result := life.get("last_memory_trim"):
                assert (
                    result["estimated_reload_ms_per_mib"] == rates[p["model"]]
                    and result["confirmed_mib"] == 2
                    and resident["reserved_mib"][domain]
                    == p["resident_mib"][domain] - 2
                )
                trim[p["model"]] = result["report"]["allocator_returned_bytes"]
            else:
                assert resident["reserved_mib"][domain] == p["resident_mib"][domain]
        chosen = by_cost[0 if policy == "interactive" else -1]["model"]
        assert set(trim) == ({chosen} if deficit == 2 else set(rates)), (
            deficit,
            rates,
            trim,
        )
        final = call(
            sock,
            dict(
                append_input=guided["id"],
                chunk=dict(sequence=0, end=True, data={"offset": [0, 0]}),
            ),
        )
        assert final["ok"] == control
        restored = {}
        for p in donors:
            metrics = lookup(p, f"resumed-{p['model']}")
            assert metrics["resident_pool_bytes"][domain]["allocated"] == 2 << 20
            if p["model"] in trim:
                life = call(sock, {"instances": True})["instances"][p["id"]][
                    "lifecycle"
                ]
                grant = life["last_resident_grant"]
                assert grant["granted_mib"] == 2 and grant["object"] == "weight/lookup"
                updated = metrics["reclaim_reload_ms_per_mib"][domain]
                # Initial load and the live grant both materialized exactly 2 MiB.
                elapsed_ms = 4 * updated - 2 * rates[p["model"]]
                assert 0 < elapsed_ms <= grant["grant_and_step_ms"]
                restored[p["model"]] = dict(
                    rebuild_ms=elapsed_ms, grant_and_step_ms=grant["grant_and_step_ms"]
                )

        return dict(
            policy=policy,
            device=domain,
            budget_mib=cfg["devices"][domain],
            shortfall_mib=deficit,
            reload_ms_per_mib=rates,
            oldest=by_cost[-1]["model"],
            allocator_returned_bytes=trim,
            confirmed_mib=2 * len(trim),
            live_weight_restores=restored,
            recovered_scores_equal=True,
            diffusion_output=final["ok"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = packages(root, args.python)
        results = [
            run(root, cfg, amount, policy)
            for amount, policy in [
                (2, "round-robin"),
                (2, "interactive"),
                (4, "interactive"),
            ]
        ]
    args.output.write_text(json.dumps(results, indent=2) + "\n")
