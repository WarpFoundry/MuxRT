"""Exercise weight lending and partially resident startup on real non-text workers."""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from tests.integration.four_gpu_tasks import EVIDENCE, requests
from tests.runtime.package_checkpoints import job as guided_request, serve
from tests.integration.service import ROOT, call

MIB = 1048576


def replay(cfg, wav):
    ref = json.loads((EVIDENCE / "reference.json").read_text())
    _, speech, embed, _ = requests(wav, ref)
    plans = {p["model"]: p for p in cfg["plans"]}
    bge, whisper, peer = [
        plans[job["model"]] for job in (embed, speech, guided_request("peer"))
    ]
    (device,) = bge["compute"]
    assert whisper["compute"] == peer["compute"] == [device]
    report = dict(device=device, audio_sha256=ref["asr"]["audio_sha256"])
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        env = os.environ | {"MUXRT_CACHE": str(folder / "cache")}
        with serve(folder, cfg, env) as sock:
            expected = {j["task"]: call(sock, j)["ok"] for j in (speech, embed)}
        assert expected["asr"]["text"] == ref["asr"]["transcript"]
        # A cold worker with room for only part of the checkpoint must execute
        # using its temporary window and leave the persistent ceiling intact.
        constrained = deepcopy(cfg)
        caps = {bge["model"]: 48, whisper["model"]: 82}
        for plan in constrained["plans"]:
            if plan["model"] in caps:
                plan["options"]["weight_cache_mib"] = caps[plan["model"]]
        with serve(folder, constrained, env) as sock:
            cold = {}
            for job in (speech, embed):
                plan = plans[job["model"]]
                initial = call(sock, job)
                assert initial["ok"] == expected[job["task"]]
                before = initial["trace"][-1]["resources"]["transfers"][
                    "bytes_by_role"
                ]["weights"]
                r = call(sock, dict(job, id="repeat-" + job["id"]))
                assert r["ok"] == expected[job["task"]]
                first, last = [r["trace"][i]["resources"] for i in (0, -1)]
                cap = caps[job["model"]] * MIB
                pool = last["resident_pool_bytes"][device]
                assert (
                    pool["allocated"]
                    == pool["quota"]
                    == first["retained_weight_bytes"]["cuda"]
                    <= cap
                )
                reloaded = last["transfers"]["bytes_by_role"]["weights"] - before
                assert reloaded > 0
                cold[job["task"]] = dict(
                    cache_mib=caps[job["model"]],
                    pool=pool,
                    repeated_request_weight_transfer_bytes=reloaded,
                    total_weight_transfer_bytes=last["transfers"]["bytes_by_role"][
                        "weights"
                    ],
                )
            report["cold"] = cold
        # Offline host returns a named object in a live multi-step ASR session.
        cat = folder / "catalog.json"
        cat.write_text(json.dumps(cfg))
        run = subprocess.run(
            [
                ROOT / "target/release/examples/renew_resident",
                cat,
                whisper["id"],
                device,
            ],
            input=json.dumps(speech),
            text=True,
            capture_output=True,
            check=True,
        )
        sdk = json.loads(run.stdout)
        assert sdk["output_equal"] and sdk["overgrant_and_duplicate_rejected"]
        report["asr_sdk"] = {
            key: sdk[key]
            for key in (
                "object",
                "granted_mib",
                "trim",
                "output_equal",
                "overgrant_and_duplicate_rejected",
            )
        }
        # A guided peer holds its session reservation across BGE requests.
        # A 4 MiB shortfall forces the already warm encoder to lend its weights.
        pressure = deepcopy(cfg)
        pressure["plans"] = [deepcopy(bge), deepcopy(peer)]
        pressure["plans"][1]["session_mib"][device] = 32
        limit = (
            sum(bge[k][device] for k in ("resident_mib", "session_mib", "work_mib"))
            + peer["resident_mib"][device]
            + 32
            - 4
        )
        pressure["devices"][device] = limit
        with serve(folder, pressure, env) as sock:
            peer_reference = call(
                sock, dict(guided_request("peer-ref"), task="sample-latent")
            )["ok"]
            assert call(sock, embed)["ok"] == expected["embedding"]
            last_transfer = None
            cycles = []
            for cycle in range(2):
                guided = guided_request("peer-" + str(cycle))
                assert call(sock, guided)["partial"] == {"completed_noise_steps": 1}
                rows = []
                for n in range(9):
                    if n == 4:
                        done = call(
                            sock,
                            dict(
                                append_input=guided["id"],
                                chunk=dict(
                                    sequence=0, end=True, data={"offset": [0, 0]}
                                ),
                            ),
                        )
                        assert done["ok"] == peer_reference
                    r = call(sock, dict(embed, id=f"embed-{cycle}-{n}"))
                    assert r.get("ok") == expected["embedding"], r.get("error")
                    data = r["trace"][-1]["resources"]
                    life = r["instance_lifecycle"][bge["id"]]
                    trim = life["last_memory_trim"]
                    assert trim["confirmed_mib"] >= 4 and "last_unload" not in life
                    owners = call(sock, {"resources": True})["owners"]
                    resident = next(
                        o
                        for o in owners
                        if o["kind"] == "resident" and o["plan"] == bge["id"]
                    )
                    assert any(o.get("request") == guided["id"] for o in owners) == (
                        n < 4
                    )
                    total = data["transfers"]["bytes_by_role"]["weights"]
                    rows.append(
                        dict(
                            peer_active=n < 4,
                            trim_mib=trim["confirmed_mib"],
                            physical_bytes=trim["report"]["allocator_returned_bytes"],
                            backed_bytes=data["resident_pool_bytes"][device][
                                "allocated"
                            ],
                            transfer_bytes=None
                            if last_transfer is None
                            else total - last_transfer,
                            loan=resident.get("released_objects_mib", {}).get(
                                device, {}
                            ),
                            grant=life.get("last_resident_grant"),
                            demand=data.get("optional_resident_object"),
                        )
                    )
                    last_transfer = total
                held, free = rows[3], rows[-1]
                assert held["loan"] and held["demand"]["object"] in held["loan"], held
                assert not free["loan"] and free["grant"]["granted_mib"] > 0, free
                assert held["transfer_bytes"] > free["transfer_bytes"] == 0, rows
                assert (
                    free["backed_bytes"] - held["backed_bytes"]
                    == held["transfer_bytes"]
                ), rows
                cycles.append(rows)
            report["embedding_service"] = dict(
                budget_mib=limit,
                cycles=cycles,
                reference_vector_sha256=hashlib.sha256(
                    json.dumps(expected["embedding"]).encode()
                ).hexdigest(),
            )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("catalog", "wav", "report"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    args.report.write_text(
        json.dumps(replay(json.loads(args.catalog.read_text()), args.wav), indent=2)
        + "\n"
    )
