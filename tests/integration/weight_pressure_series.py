"""Measure reload traffic and repeated inference while a guided GPU session stays live."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import sys
import tempfile
import time

from tests.runtime.package_checkpoints import job as guided_request, serve
from tests.scheduler.prefill_cache_budget import MIB, deployment, prompt
from tests.integration.service import call


LENGTHS = (241, 321, 401, 481)


def request(index, length):
    job = prompt()
    job["id"] = f"text-{index}"
    job["input"]["input_ids"] = list(range(40, 40 + length))
    return job


def reference(catalog):
    (text,) = catalog["plans"]
    full = deployment(catalog, text["options"]["kv_pool_mib"], 0)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with serve(
            root, full, os.environ | {"MUXRT_CACHE": str(root / "cache")}
        ) as sock:
            return {n: call(sock, request(i, n))["ok"] for i, n in enumerate(LENGTHS)}


def run(catalog, peer_catalog, expected, rounds, runner=None):
    cfg = deployment(catalog, 0, 2, runner)
    (text,) = cfg["plans"]
    (peer,) = peer_catalog["plans"]
    (device,) = text["compute"]
    assert peer["compute"] == [device]
    cfg["devices"][device] += peer["resident_mib"][device] + peer["session_mib"][device]
    cfg["plans"].append(peer)
    cfg["plugins"].update(peer_catalog["plugins"])
    rows = []
    last_transfer = 0
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with serve(root, cfg, os.environ | {"MUXRT_CACHE": str(root / "cache")}) as sock:
            guided = guided_request("guided")
            isolated = call(sock, dict(guided, id="control", task="sample-latent"))[
                "ok"
            ]
            assert call(sock, guided)["partial"] == {"completed_noise_steps": 1}
            for i, n in enumerate([241] * (rounds + 1) + list(LENGTHS[1:])):
                start = time.perf_counter()
                reply = call(sock, request(i, n))
                elapsed = 1000 * (time.perf_counter() - start)
                assert "ok" in reply, reply
                fills = [t for t in reply["trace"] if t["phase"] == "prefill"]
                assert sum(t["tokens"] for t in fills) == n
                final = fills[-1]["resources"]
                transfer = final["transfers"]["bytes_by_role"]["weights"]
                pool = final["kv_pages"]
                assert pool["allocated_bytes"] <= pool["budget_bytes"]
                trim = reply["instance_lifecycle"][text["id"]]["last_memory_trim"]
                assert trim["report"]["page_released_mib"] == 0
                owners = call(sock, {"resources": True})["owners"]
                assert any(
                    r.get("request") == "guided" and r["kind"] == "session"
                    for r in owners
                ), (i, owners)
                rows.append(
                    dict(
                        length=n,
                        elapsed_ms=elapsed,
                        prefill_widths=[t["tokens"] for t in fills],
                        retained_bytes=final["retained_weight_bytes"]["cuda"],
                        weight_transfer_bytes=transfer - last_transfer,
                        pool_mib=pool["budget_bytes"] // MIB,
                        output=reply["ok"],
                        full_pool_top_id=expected[n]["ids"][0],
                        last_trim_bytes=trim["report"]["removed_weight_bytes"],
                        last_confirmed_mib=trim["confirmed_mib"],
                    )
                )
                last_transfer = transfer
            end = call(
                sock,
                dict(
                    append_input="guided",
                    chunk=dict(sequence=0, end=True, data={"offset": [0, 0]}),
                ),
            )
            assert (
                end["ok"] == isolated
                and "last_park" not in end["instance_lifecycle"][peer["id"]]
            )
    warm = rows[1 : rounds + 1]
    return dict(
        device=device,
        device_budget_mib=cfg["devices"][device],
        rows=rows,
        warm_median_ms=median(r["elapsed_ms"] for r in warm),
        warm_requests_per_second=rounds * 1000 / sum(r["elapsed_ms"] for r in warm),
        warm_transfer_bytes=sum(r["weight_transfer_bytes"] for r in warm),
        diffusion_output=isolated,
    )


def check_outputs(catalog, results, runner):
    (text,) = catalog["plans"]
    cfg = deployment(catalog, text["options"]["kv_pool_mib"], 0, runner)
    (plan,) = cfg["plans"]
    plugin = Path(cfg["plugins"][plan["plugin"]]["args"][-1])
    sys.path.insert(0, str(plugin.resolve().parent))
    from runner import Instance

    worker = Instance(plan)
    maximum = plan["chunk"]
    controls = {}

    def isolated(widths, selected=()):
        cache_key = (widths, selected)
        if cache_key not in controls:
            job = request(0, sum(widths))
            if selected:
                job["input"]["select_ids"] = list(selected)
            worker.open(job)
            for width in widths:
                plan["chunk"] = width
                tick = worker.tick(job["id"])
                assert tick["phase"] == "prefill" and tick["tokens"] == width
            controls[cache_key] = tick["output"]
            worker.release_session(job["id"])
        return controls[cache_key]

    for series in results.values():
        differences = {}
        for row in series["rows"]:
            widths = tuple(row["prefill_widths"])
            assert row["output"] == isolated(widths)
            actual = row["output"]["ids"][0]
            other = row["full_pool_top_id"]
            if actual != other:
                n = row["length"]
                full = (maximum,) * (n // maximum) + (
                    (n % maximum,) if n % maximum else ()
                )
                selected = (actual, other)
                differences[n] = dict(
                    sliced_widths=widths,
                    full_pool_widths=full,
                    sliced=isolated(widths, selected),
                    full_pool=isolated(full, selected),
                )
        series["different_top_ids_by_chunking"] = differences


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text", type=Path)
    p.add_argument("peer", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--baseline-runner", type=Path)
    p.add_argument("--rounds", type=int, default=12)
    args = p.parse_args()
    assert args.rounds > 0
    catalog, peer = [json.loads(path.read_text()) for path in (args.text, args.peer)]
    expected = reference(catalog)
    results = {}
    if args.baseline_runner:
        results["whole_layer"] = run(
            catalog, peer, expected, args.rounds, args.baseline_runner
        )
    results["current"] = run(catalog, peer, expected, args.rounds)
    if args.baseline_runner:
        old, new = results["whole_layer"], results["current"]
        assert old["diffusion_output"] == new["diffusion_output"]
        assert new["rows"][0]["last_trim_bytes"] < old["rows"][0]["last_trim_bytes"]
        assert new["warm_transfer_bytes"] < old["warm_transfer_bytes"]
    check_outputs(catalog, results, args.baseline_runner)
    args.report.write_text(json.dumps(results, indent=2) + "\n")
