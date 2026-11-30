"""Replay a cold long prefill with bounded cache grants on a real GPU."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import tempfile

from tests.runtime.package_checkpoints import job as guided_request, serve
from tests.integration.service import ROOT, call

MIB = 1048576


def deployment(catalog, initial, extra, runner=None):
    catalog = deepcopy(catalog)
    (plan,) = catalog["plans"]
    (device,) = plan["compute"]
    maximum = plan["options"]["kv_pool_mib"]
    resident = plan["resident_mib"][device]
    previous = maximum - plan["cache_growth_mib"][device]
    plan["resident_mib"][device] = resident - previous + initial
    plan["cache_growth_mib"] = {device: maximum - initial}
    catalog["devices"][device] = (
        sum(plan[key][device] for key in ("work_mib", "resident_mib", "session_mib"))
        + extra
    )
    if runner:
        catalog["plugins"][plan["plugin"]]["args"][-1] = str(runner.resolve())
    return catalog


def prompt():
    return dict(
        id="prompt",
        task="next-token",
        trace=True,
        input=dict(input_ids=list(range(40, 281)), k=1),
    )


def replay(catalog, initial, extra, runner=None):
    catalog = deployment(catalog, initial, extra, runner)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "catalog.json"
        path.write_text(json.dumps(catalog))
        raw = subprocess.run(
            [ROOT / "target/release/muxrt", "run", path],
            input=json.dumps(prompt()) + "\n",
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
    return summarize(json.loads(raw.stdout))


def summarize(row):
    if "error" in row:
        return {"error": row["error"]}
    steps = []
    for tick in row["trace"]:
        data = tick["resources"]
        if tick["phase"] == "cache_wait":
            steps.append(dict(phase="wait", minimum_mib=data["requested_cache_mib"]))
        else:
            assert tick["phase"] == "prefill"
            pool = data["kv_pages"]
            assert pool["allocated_bytes"] <= pool["budget_bytes"]
            steps.append(
                dict(
                    phase="prefill",
                    tokens=tick["tokens"],
                    pool_mib=pool["budget_bytes"] // MIB,
                )
            )
    return dict(steps=steps, output=row["ok"])


def with_guided_session(catalog, peer_catalog, control, baseline=None):
    cfg = deployment(catalog, initial=0, extra=2)
    (text,) = cfg["plans"]
    (peer,) = peer_catalog["plans"]
    (device,) = text["compute"]
    assert peer["compute"] == [device]
    cfg["devices"][device] += peer["resident_mib"][device] + peer["session_mib"][device]
    cfg["plans"].append(peer)
    cfg["plugins"].update(peer_catalog["plugins"])
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        binary = baseline.resolve() if baseline else ROOT / "target/release/muxrt"
        with serve(
            root, cfg, os.environ | {"MUXRT_CACHE": str(root / "cache")}, binary=binary
        ) as sock:
            guided = guided_request("guided")
            reference = call(sock, dict(guided, id="reference", task="sample-latent"))[
                "ok"
            ]
            partial = call(sock, guided)
            assert partial["partial"] == {"completed_noise_steps": 1}
            result = call(sock, prompt())
            text_row = summarize(result)
            trim = result["instance_lifecycle"][text["id"]].get("last_memory_trim")
            owners = call(sock, {"resources": True})["owners"]
            (owner,) = [r["kind"] for r in owners if r.get("request") == "guided"]
            end = call(
                sock,
                dict(
                    append_input="guided",
                    chunk=dict(sequence=0, end=True, data={"offset": [0, 0]}),
                ),
            )
            assert end["ok"] == reference
            history = end["instance_lifecycle"][peer["id"]]
            if baseline:
                assert owner == "host_checkpoint" and "last_park" in history
            else:
                assert (
                    owner == "session"
                    and "last_unload" not in history
                    and "last_park" not in history
                )
                assert (
                    trim["confirmed_mib"] >= 1
                    and trim["report"]["page_released_mib"] == 0
                )
    steps = text_row["steps"]
    assert steps[0] == dict(phase="wait", minimum_mib=1)
    assert steps[1]["pool_mib"] == 2 and 0 < steps[1]["tokens"] < 241
    assert sum(s.get("tokens", 0) for s in steps) == 241
    delta = compare(text_row["output"], control["output"])
    return dict(
        **text_row,
        domain=device,
        device_budget_mib=cfg["devices"][device],
        max_abs_logp_delta=delta,
        peer_output=reference,
        peer_state_during_prefill=owner,
        requester_trim=trim,
    )


def compare(observed, expected):
    assert observed["ids"] == expected["ids"]
    delta = max(
        abs(observed["logp"][0] - expected["logp"][0]),
        abs(observed["tail_logp"] - expected["tail_logp"]),
    )
    assert delta <= 0.125, (observed, expected)
    return delta


def verify(catalog, baseline):
    maximum = catalog["plans"][0]["options"]["kv_pool_mib"]
    control = replay(catalog, maximum, 0)
    assert control["steps"] == [dict(phase="prefill", tokens=241, pool_mib=maximum)]
    rows = {}
    for label, initial, extra in [
        ("already_granted", 1, 0),
        ("minimum", 0, 1),
        ("preferred", 0, maximum),
    ]:
        row = replay(catalog, initial, extra)
        assert "output" in row, row
        steps = row["steps"]
        fills = [s for s in steps if s["phase"] == "prefill"]
        assert sum(s["tokens"] for s in fills) == 241
        if initial:
            assert steps[0] == fills[0]
        else:
            assert steps[0] == dict(phase="wait", minimum_mib=1)
        if label == "preferred":
            assert len(fills) == 1 and fills[0]["pool_mib"] > 1
        else:
            assert fills[0]["pool_mib"] == 1 and fills[0]["tokens"] < 241
        delta = compare(row["output"], control["output"])
        rows[label] = dict(**row, max_abs_logp_delta=delta)
    if baseline:
        for label, initial, extra in [
            ("before_already_granted", 1, 0),
            ("before_minimum", 0, 1),
        ]:
            rows[label] = replay(catalog, initial, extra, baseline)
    return dict(full_pool_reference=control, **rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogs", nargs="+", type=Path)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--baseline-runner", type=Path)
    p.add_argument("--denoiser-catalog", type=Path)
    p.add_argument("--baseline-service", type=Path)
    args = p.parse_args()
    results = {}
    for path in args.catalogs:
        catalog = json.loads(path.read_text())
        layout = catalog["plans"][0]["options"].get("kv_format", "native")
        results[layout] = verify(catalog, args.baseline_runner)
        if layout == "native" and args.denoiser_catalog:
            peer = json.loads(args.denoiser_catalog.read_text())
            control = results[layout]["full_pool_reference"]
            results[layout]["shared_gpu"] = with_guided_session(catalog, peer, control)
            if args.baseline_service:
                results[layout]["before_requester_trim"] = with_guided_session(
                    catalog, peer, control, args.baseline_service
                )
    args.report.write_text(json.dumps(results, indent=2) + "\n")
