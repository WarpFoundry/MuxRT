"""Release a live peer's session budget, then repeat the pressure cycle on one GPU."""

import argparse
import json
import os
from pathlib import Path
import tempfile

from tests.runtime.package_checkpoints import job as guided_request, serve
from tests.scheduler.prefill_cache_budget import MIB, deployment, prompt
from tests.integration.service import call


def run(text_catalog, peer_catalog, runner=None):
    cfg = deployment(text_catalog, initial=0, extra=2, runner=runner)
    (text,) = cfg["plans"]
    (device,) = text["compute"]
    peer = dict(peer_catalog["plans"][0], session_mib={device: 4})
    cfg["devices"][device] += peer["resident_mib"][device] + peer["session_mib"][device]
    cfg["plans"].append(peer)
    cfg["plugins"].update(peer_catalog["plugins"])
    rows = []
    last_transfer = 0
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with serve(root, cfg, os.environ | {"MUXRT_CACHE": str(root / "cache")}) as sock:
            guided = guided_request("guided")
            isolated = call(
                sock, dict(guided, id="peer-control", task="sample-latent")
            )["ok"]

            def text_request(stage, length=241):
                nonlocal last_transfer
                job = dict(prompt(), id=f"text-{len(rows)}")
                job["input"]["input_ids"] = list(range(40, 40 + length))
                result = call(sock, job)
                assert "ok" in result, result
                last = result["trace"][-1]["resources"]
                transfer = last["transfers"]["bytes_by_role"]["weights"]
                life = result["instance_lifecycle"][text["id"]]
                trim = life["last_memory_trim"]
                owners = call(sock, {"resources": True})["owners"]
                resident = next(
                    r
                    for r in owners
                    if r["kind"] == "resident" and r["plan"] == text["id"]
                )
                if stage in ("held", "multi-held"):
                    assert any(
                        r["kind"] == "session" and r.get("request") == guided["id"]
                        for r in owners
                    )
                row = dict(
                    stage=stage,
                    length=length,
                    output=result["ok"],
                    transfer=transfer - last_transfer,
                    retained=last["retained_weight_bytes"]["cuda"],
                    demand=last.get("optional_resident_object"),
                    grant=life.get("last_resident_grant"),
                    trim=trim["confirmed_mib"],
                    loans=trim["report"].get("released_objects_mib", {}),
                    page_budget=last["kv_pages"]["budget_bytes"],
                    charged_mib=resident["reserved_mib"][device],
                    outstanding=resident.get("released_objects_mib", {}).get(
                        device, {}
                    ),
                )
                last_transfer = transfer
                rows.append(row)
                return row

            def finish_peer():
                done = call(
                    sock,
                    dict(
                        append_input=guided["id"],
                        chunk=dict(sequence=0, end=True, data={"offset": [0, 0]}),
                    ),
                )
                assert (
                    done["ok"] == isolated
                    and "last_park" not in done["instance_lifecycle"][peer["id"]]
                )

            for cycle in range(2):
                guided["id"] = f"peer-{cycle}"
                assert call(sock, guided)["partial"] == {"completed_noise_steps": 1}
                held = [text_request("held") for _ in range(4)]
                assert all(row["output"] == held[-1]["output"] for row in held[1:])
                if not runner:
                    assert (
                        held[-1]["demand"]
                        and held[-1]["demand"]["object"] in held[-1]["loans"]
                    ), held
                finish_peer()
                free = [text_request("released") for _ in range(3)]
                assert all(row["output"] == held[-1]["output"] for row in free)
                if runner:
                    assert free[-1]["transfer"] == held[-1]["transfer"]
                else:
                    grant = free[-1]["grant"]
                    assert (
                        grant["object"] == held[-1]["demand"]["object"]
                        and grant["granted_mib"] == 1
                    )
                    assert free[-1]["retained"] == held[-1]["retained"] + MIB
                    assert (
                        held[-1]["outstanding"][grant["object"]] == 1
                        and not free[-1]["outstanding"]
                    )
                    assert free[-1]["charged_mib"] == held[-1]["charged_mib"] + 1
                    assert free[-1]["transfer"] == held[-1]["transfer"] - MIB
                    assert all(
                        row["page_budget"] == held[-1]["page_budget"] for row in free
                    )
                    assert free[-1]["demand"] is None
            guided["id"] = "peer-longer-prefill"
            assert call(sock, guided)["partial"] == {"completed_noise_steps": 1}
            for length in (241, 321, 401, 481):
                text_request("multi-held", length)
            held = text_request("multi-held")
            finish_peer()
            partial = [text_request("partial") for _ in range(8)]
            assert all(row["output"] == held["output"] for row in partial)
            if not runner:
                before = sum(held["outstanding"].values())
                after = sum(partial[-1]["outstanding"].values())
                assert 0 < after < before, (held, partial)
                assert (
                    partial[-1]["charged_mib"] - held["charged_mib"] == before - after
                )
                assert (
                    partial[-1]["retained"] - held["retained"] == (before - after) * MIB
                )
                assert (
                    partial[-1]["transfer"] == held["transfer"] - (before - after) * MIB
                )
                assert partial[-2]["outstanding"] == partial[-1]["outstanding"]
    return dict(
        device=device,
        device_budget_mib=cfg["devices"][device],
        peer_output=isolated,
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text", type=Path)
    p.add_argument("peer", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--baseline-runner", type=Path)
    args = p.parse_args()
    catalogs = [json.loads(f.read_text()) for f in (args.text, args.peer)]
    result = {}
    if args.baseline_runner:
        result["before"] = run(*catalogs, args.baseline_runner)
    result["after"] = run(*catalogs)
    if "before" in result:
        assert [r["output"] for r in result["before"]["rows"]] == [
            r["output"] for r in result["after"]["rows"]
        ]
    args.report.write_text(json.dumps(result, indent=2) + "\n")
