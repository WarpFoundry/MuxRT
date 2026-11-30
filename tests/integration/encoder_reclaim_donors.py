"""Admit a third CUDA session by reclaiming live weights from Whisper and BGE together."""

import argparse
from copy import deepcopy
import json
import os
from statistics import median
from pathlib import Path
import tempfile

from tests.integration.four_gpu_tasks import EVIDENCE, requests
from tests.runtime.package_checkpoints import job as guided_request, serve
from tests.integration.service import ROOT, call


def replay(cfg, wav, baseline=None):
    binary = baseline.resolve() if baseline else ROOT / "target/release/muxrt"
    cfg = deepcopy(cfg)
    plans = {p["model"]: p for p in cfg["plans"]}
    reference = json.loads((EVIDENCE / "reference.json").read_text())
    _, speech, embed, _ = requests(wav, reference)
    guided = guided_request("peer")
    target = plans[guided["model"]]
    (domain,) = target["compute"]
    target.pop("batch_work_mib")
    target.pop("step_batch")
    # Hold the session at an input boundary, then return this reservation at completion.
    target["session_mib"][domain] = 384
    deficit = 90
    maximum = (
        sum(p["resident_mib"][domain] for p in cfg["plans"])
        + target["session_mib"][domain]
        + target["work_mib"][domain]
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        env = os.environ | {
            "MUXRT_CACHE": str(root / "cache"),
            "MUXRT_POLICY": "interactive",
        }
        with serve(root, cfg, env, binary=binary) as sock:
            latent = call(sock, dict(guided, id="control", task="sample-latent"))["ok"]
        cfg["devices"][domain] = maximum - deficit
        with serve(root, cfg, env, binary=binary) as sock:
            control = {}
            rows = {}
            for job in (speech, embed):
                r = call(sock, job)
                control[job["task"]] = r["ok"]
                metrics = r["trace"][-1]["resources"]
                reclaimable = metrics["reclaimable_mib"][domain]
                assert 0 < reclaimable < deficit
                rows[job["task"]] = dict(
                    reclaimable_mib=reclaimable,
                    before_bytes=metrics["retained_weight_bytes"]["cuda"],
                    reload_ms_per_mib=metrics["reclaim_reload_ms_per_mib"][domain],
                )
            assert control["asr"]["text"] == reference["asr"]["transcript"]
            assert sum(r["reclaimable_mib"] for r in rows.values()) >= deficit
            opened = call(sock, guided)
            assert opened.get("partial") == {"completed_noise_steps": 1}, opened.get(
                "error"
            )
            instances = call(sock, {"instances": True})["instances"]
            owners = call(sock, {"resources": True})["owners"]
            assert any(o.get("request") == guided["id"] for o in owners)
            for job in (speech, embed):
                p = plans[job["model"]]
                life = instances[p["id"]]["lifecycle"]
                if baseline:
                    if "last_unload" in life:
                        assert all(o.get("plan") != p["id"] for o in owners)
                        rows[job["task"]]["unloaded_mib"] = life["last_unload"][
                            "released_reservation_mib"
                        ][domain]
                    continue
                assert "last_unload" not in life, life
                trim = life["last_memory_trim"]
                owner = next(
                    o
                    for o in owners
                    if o["kind"] == "resident" and o["plan"] == p["id"]
                )
                assert (
                    p["resident_mib"][domain] - owner["reserved_mib"][domain]
                    == trim["confirmed_mib"]
                    > 0
                )
                rows[job["task"]].update(
                    requested_mib=trim["requested_mib"],
                    confirmed_mib=trim["confirmed_mib"],
                    physical_bytes=trim["report"]["allocator_returned_bytes"],
                    removed_bytes=trim["report"]["removed_weight_bytes"],
                )
            if baseline:
                assert sum(r.get("unloaded_mib", 0) for r in rows.values()) >= deficit
            else:
                assert sum(r["confirmed_mib"] for r in rows.values()) >= deficit
            final = call(
                sock,
                dict(
                    append_input=guided["id"],
                    chunk=dict(sequence=0, end=True, data={"offset": [0, 0]}),
                ),
            )
            assert final["ok"] == latent
            for job in (speech, embed):
                r = call(sock, dict(job, id="resume-" + job["id"]))
                assert r.get("ok") == control[job["task"]], r.get("error")
                rows[job["task"]]["resume_ms"] = r["elapsed_ms"]
                if not baseline:
                    assert (
                        "last_unload"
                        not in r["instance_lifecycle"][plans[job["model"]]["id"]]
                    )
    return dict(
        device=domain,
        budget_mib=cfg["devices"][domain],
        shortfall_mib=deficit,
        donors=rows,
        diffusion=latent,
        audio_sha256=reference["asr"]["audio_sha256"],
        transcript=control["asr"]["text"],
        embedding_shape=[
            len(control["embedding"]["vectors"]),
            len(control["embedding"]["vectors"][0]),
        ],
        embedding_exact=True,
        asr_tokens_exact=True,
    )


def consecutive_offers(catalog):
    cfg = deepcopy(catalog)
    bge, target = [
        next(p for p in cfg["plans"] if task in p["tasks"])
        for task in ("embedding", "guided-latent")
    ]
    cfg["plans"] = [bge, target]
    (domain,) = bge["compute"]
    target.pop("batch_work_mib")
    target.pop("step_batch")
    target["session_mib"][domain] = 24
    cfg["devices"][domain] = (
        bge["resident_mib"][domain]
        + target["resident_mib"][domain]
        + target["work_mib"][domain]
        + target["session_mib"][domain]
        - 4
    )
    embed = dict(
        id="bge-control",
        model=bge["model"],
        task="embedding",
        trace=True,
        input={"texts": ["共享内存额度"]},
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with serve(
            root,
            cfg,
            os.environ
            | {"MUXRT_CACHE": str(root / "cache"), "MUXRT_POLICY": "interactive"},
        ) as sock:
            control = call(sock, embed)["ok"]
            rows = []
            # No inference in the donating worker between the two incoming sessions.
            for ident in ("first", "second"):
                assert call(sock, guided_request(ident))["partial"] == {
                    "completed_noise_steps": 1
                }
                life = call(sock, {"instances": True})["instances"][bge["id"]][
                    "lifecycle"
                ]
                trim = life["last_memory_trim"]
                needed = 4 if not rows else 28 - rows[0]["confirmed_mib"]
                assert (
                    "last_unload" not in life and trim["requested_mib"] == needed > 0
                ), life
                assert trim["confirmed_mib"] >= needed, trim
                owners = call(sock, {"resources": True})["owners"]
                owner = next(
                    r
                    for r in owners
                    if r.get("plan") == bge["id"] and r["kind"] == "resident"
                )
                loans = owner["released_objects_mib"][domain]
                report = life["last_memory_trim"]["report"]
                rows.append(
                    dict(
                        outstanding=dict(loans),
                        requested_mib=needed,
                        confirmed_mib=trim["confirmed_mib"],
                        reserved_mib=owner["reserved_mib"][domain],
                        remaining_offer_mib=report["reclaimable_mib"][domain],
                    )
                )
            assert rows[0]["outstanding"].items() < rows[1]["outstanding"].items()
            assert sum(rows[1]["outstanding"].values()) == sum(
                r["confirmed_mib"] for r in rows
            )
            assert (
                rows[0]["reserved_mib"] - rows[1]["reserved_mib"]
                == rows[1]["confirmed_mib"]
            )
            results = [
                call(
                    sock,
                    dict(
                        append_input=ident,
                        chunk=dict(sequence=0, end=True, data={"offset": [0, 0]}),
                    ),
                )["ok"]
                for ident in ("first", "second")
            ]
            assert results[0] == results[1]
            assert call(sock, dict(embed, id="bge-resume"))["ok"] == control
            return dict(rows=rows, diffusion=results[0], embedding_exact=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("catalog", "wav", "report"):
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--baseline",
        type=Path,
        help="service binary from before multi-instance reclaim",
    )
    p.add_argument("--repeat", type=int, default=1)
    args = p.parse_args()
    if args.repeat < 1:
        p.error("--repeat must be positive")
    cfg = json.loads(args.catalog.read_text())
    runs = []
    modes = (
        [("baseline", args.baseline), ("current", None)]
        if args.baseline
        else [("current", None)]
    )
    for index in range(args.repeat):
        run = {
            key: replay(cfg, args.wav, binary)
            for key, binary in (modes if index % 2 == 0 else reversed(modes))
        }
        if args.baseline:
            assert run["baseline"]["diffusion"] == run["current"]["diffusion"]
        runs.append(run)
    # The clients submit one ASR and then one embedding after the foreground session closes.
    medians = {
        key: median(
            sum(row["resume_ms"] for row in r[key]["donors"].values()) for r in runs
        )
        for key, _ in modes
    }
    args.report.write_text(
        json.dumps(
            dict(
                runs=runs,
                median_two_request_ms=medians,
                consecutive_offers=consecutive_offers(cfg),
            ),
            indent=2,
        )
        + "\n"
    )
