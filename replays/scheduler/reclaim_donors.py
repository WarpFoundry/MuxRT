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

from tests.harness.package_checkpoints import job as guided_request, serve
from tests.harness.service import ROOT, call


def packages(root, python, *, larger_packed=False):
    sys.path[:0] = [str(ROOT / "src/platform/python"), str(ROOT / "src")]
    from runtime.model_package import definition

    packed = root / "packed"
    shutil.copytree(ROOT / "tests/fixtures/packed_lookup", packed)
    src = packed / "muxrt_model.py"
    data = bytes(range(256)) * 512
    (packed / "table.bin").write_bytes(data * (2 if larger_packed else 1))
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
    (dense / "muxrt_model.json").write_text(json.dumps(spec))
    if larger_packed:
        spec = definition(src.read_text())
        spec.update(entrypoint="muxrt_model:load_model", files=["muxrt_model.py", "table.bin"])
        pool = spec["targets"]["cuda"]["provider_options"]["checkpoint_weights"]
        pool.update(cache_mib=4, stream_mib=4)
        (packed / "muxrt_model.json").write_text(json.dumps(spec))
    cfg = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                ROOT / "src/products/muxrt/tools/catalog.py",
                packed,
                dense,
                ROOT / "src/products/muxrt/examples/latent_denoiser",
                "--gpu-only",
                "--legacy-elastic",
                "--python",
                python,
            ]
        )
    )
    return cfg


def run(
    root,
    catalog,
    deficit,
    policy,
    *,
    binary=ROOT / "target/release/muxrt",
    compare_whole=False,
    baseline=False,
):
    cfg = deepcopy(catalog)
    first, second, target = cfg["plans"]
    # Use a single-request foreground plan with its declared 32 MiB workspace.
    target.pop("step_batch")
    target.pop("batch_work_mib")
    donors = [first, second]
    sizes = {p["model"]: 2 for p in donors}
    if compare_whole:
        replica = dict(
            second, id=second["id"] + "-replica", model=second["model"] + "-replica"
        )
        cfg["plans"].append(replica)
        donors.append(replica)
        sizes.update({first["model"]: 4, replica["model"]: 2})
    (domain,) = first["compute"]
    total = sum(p["resident_mib"][domain] for p in cfg["plans"])
    cfg["devices"][domain] = (
        total + target["session_mib"][domain] + target["work_mib"][domain] - deficit
    )
    with serve(
        root,
        cfg,
        os.environ | {"MUXRT_CACHE": str(root / "cache"), "MUXRT_POLICY": policy},
        binary=binary,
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
            assert metrics["reclaimable_mib"][domain] == sizes[p["model"]]
        by_cost = sorted(donors, key=lambda p: rates[p["model"]])
        assert rates[by_cost[0]["model"]] < rates[by_cost[1]["model"]]
        if compare_whole:
            assert by_cost[-1] == first and all(
                rates[p["model"]] < rates[first["model"]] for p in donors[1:]
            ), rates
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
            size = sizes[p["model"]]
            resident = next(
                o for o in owners if o["kind"] == "resident" and o["plan"] == p["id"]
            )
            life = instances[p["id"]]["lifecycle"]
            assert "last_unload" not in life
            if result := life.get("last_memory_trim"):
                assert (
                    result["estimated_reload_ms_per_mib"] == rates[p["model"]]
                    and result["confirmed_mib"] == size
                    and resident["reserved_mib"][domain]
                    == p["resident_mib"][domain] - size
                )
                trim[p["model"]] = result["report"]["allocator_returned_bytes"]
            else:
                assert resident["reserved_mib"][domain] == p["resident_mib"][domain]
        chosen = by_cost[0 if policy == "interactive" else -1]["model"]
        expected = {chosen} if deficit == 2 else set(rates)
        if compare_whole:
            expected = (
                {first["model"]} if baseline else {p["model"] for p in donors[1:]}
            )
        assert set(trim) == expected, (deficit, rates, trim, expected)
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
            size = sizes[p["model"]]
            assert metrics["resident_pool_bytes"][domain]["allocated"] == size << 20
            if p["model"] in trim:
                life = call(sock, {"instances": True})["instances"][p["id"]][
                    "lifecycle"
                ]
                grant = life["last_resident_grant"]
                assert (
                    grant["granted_mib"] == size and grant["object"] == "weight/lookup"
                )
                updated = metrics["reclaim_reload_ms_per_mib"][domain]
                # Initial load and the live grant each materialized the whole object.
                elapsed_ms = size * (2 * updated - rates[p["model"]])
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
            confirmed_mib=sum(sizes[model] for model in trim),
            live_weight_restores=restored,
            recovered_scores_equal=True,
            diffusion_output=final["ok"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--compare-whole",
        type=Path,
        metavar="OLD_BINARY",
        help="compare one 4 MiB packed donor with two 2 MiB dense donors",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = packages(root, args.python, larger_packed=args.compare_whole is not None)
        if args.compare_whole:
            results = [
                run(
                    root,
                    cfg,
                    4,
                    "interactive",
                    binary=args.compare_whole.resolve(),
                    compare_whole=True,
                    baseline=True,
                ),
                run(root, cfg, 4, "interactive", compare_whole=True),
            ]
        else:
            results = [
                run(root, cfg, amount, policy)
                for amount, policy in [
                    (2, "round-robin"),
                    (2, "interactive"),
                    (4, "interactive"),
                ]
            ]
    args.output.write_text(json.dumps(results, indent=2) + "\n")
