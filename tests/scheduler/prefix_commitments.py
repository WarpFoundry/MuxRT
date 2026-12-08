"""Compete for a GPU quota with an open Radix tree, then reuse the saved prefix."""

import argparse
import json
import os
from pathlib import Path
import tempfile

from tests.scheduler.device_headroom import catalog, set_control, wait_domain
from tests.runtime.package_checkpoints import serve
from tests.integration.packaged_models import reference
from tests.integration.service import ROOT, call
from tests.integration.service_relocation import wait_for

MIB = 1 << 20


def replay(models, bases, python, diffusion=False):
    config = catalog(
        models / "Qwen3.5-0.8B",
        ROOT / "products/muxrt/examples/latent_denoiser" if diffusion else models / "kev-0.8b",
        "--bases",
        bases,
        "--gpu-only",
        "--python",
        python,
        "--chunk",
        "12",
        "--context",
        "512",
    )
    text, rival = config["plans"]
    page_limit = 2 if diffusion else 64
    (device,) = text["compute"]
    text["options"].update(
        kv_page_tokens=8,
        kv_pool_mib=page_limit,
        prefix_cache_mib=104,
        prefix_share_scope="test",
    )
    text["resident_mib"][device] += page_limit + 104
    config["prewarm"] = [text["id"]] if diffusion else [text["id"], rival["id"]]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        reading = folder / "free"

        def sample(mib):
            set_control(reading, json.dumps({device: mib}))

        sample(config["devices"][device])
        config["memory_probes"]["cuda"]["command"] = dict(
            program="/bin/cat", args=[str(reading)]
        )
        with serve(folder, config, os.environ.copy()) as sock:
            wait_for(sock, config["prewarm"][-1], "ready")
            seed = dict(
                id="seed",
                model=text["model"],
                task="next-token",
                trace=True,
                input=dict(
                    input_ids=list(range(42, 95)), k=4, prefix_share_scope="test"
                ),
            )
            first = call(sock, seed)
            assert "ok" in first, first
            metrics = first["trace"][-1]["resources"]
            pool = metrics["resident_pool_bytes"][device]
            pages = metrics["kv_pages"]["allocated_bytes"]
            indexed = pool["allocated"] - pages
            assert 0 < indexed < 104 * MIB
            unbacked = (pool["quota"] - pool["allocated"] + MIB - 1) // MIB
            need = rival["session_mib"][device]
            if diffusion:
                need += (
                    rival["resident_mib"][device] + rival["batch_work_mib"][0][device]
                )
                deficit = pool["revocable_mib"]
            else:
                need += rival["work_mib"][device]
                deficit = 8
            controlled = need + unbacked - deficit
            if diffusion:
                assert deficit > (page_limit * MIB - pages) // MIB > 0
            sample(controlled)
            row = wait_domain(
                sock,
                device,
                lambda r: (
                    r["observed_free_mib"] == controlled
                    and r["grantable_mib"] == need - deficit
                ),
            )
            req = dict(
                id="decision",
                task="classify",
                model=rival["model"],
                trace=True,
                deadline_ms=15000,
                input=dict(
                    state="The parcel was delivered to Marie.",
                    question="Who received the parcel?",
                    options=["David", "Marie"],
                ),
            )
            if diffusion:
                req.update(task="sample-latent", input={"noise": [0.5, -0.25]})
            reply = call(sock, req)
            if diffusion:
                weights = [(2, -1, 1, 0, 3, -3), (-2, 3, 0, 1, 1, 2)]
                expected = reference(
                    [[v / 8 for v in row] for row in weights], req["input"]["noise"]
                )
                error = max(
                    abs(a - b)
                    for a, b in zip(reply["ok"]["latent"], expected, strict=True)
                )
                assert error < 1e-6
            else:
                assert reply["ok"]["option_index"] == 1
            life = reply["instance_lifecycle"][text["id"]]
            revoked = life["last_pool_revocation"]
            assert (
                revoked["requested_mib"] == revoked["revoked_mib"] == deficit
                and "last_unload" not in life
                and "last_memory_trim" not in life
                and "last_weight_trim" not in life
            )
            after = revoked["report"]["resident_pool_bytes"][device]
            assert (
                after["quota"] == pool["quota"] - deficit * MIB
                and after["allocated"] == pool["allocated"]
            )
            detail = revoked["report"]
            assert detail["prefix_mib"] > 0
            assert detail["page_mib"] == (
                (page_limit * MIB - pages) // MIB if diffusion else 0
            )
            assert detail["prefix_mib"] + detail["page_mib"] == deficit
            sample(config["devices"][device])
            wait_domain(
                sock,
                device,
                lambda r: r["observed_free_mib"] == config["devices"][device],
            )
            reused = call(sock, dict(seed, id="reused"))
            assert reused["ok"] == first["ok"]
            hit = reused["trace"][0]["resources"]["prefix_hit_tokens"]
            assert hit == 48
            extended = dict(
                seed,
                id="extended",
                input={**seed["input"], "input_ids": list(range(42, 193))},
            )
            long_reply = call(sock, extended)
            assert "ok" in long_reply, long_reply
            grants = long_reply["instance_lifecycle"][text["id"]]["last_cache_grant"]
            assert grants["granted_mib"] > 0
            repeat = call(sock, dict(extended, id="extended-repeat"))
            assert repeat["ok"] == long_reply["ok"]
            assert repeat["trace"][0]["resources"]["prefix_hit_tokens"] == 144
            return dict(
                device=device,
                probe="controlled free MiB; both models use CUDA",
                rival=rival["model"],
                granted_after_pressure=grants,
                revoked_prefix_mib=detail["prefix_mib"],
                revoked_page_mib=detail["page_mib"],
                diffusion_max_abs_error=error if diffusion else None,
                controlled_free_mib=controlled,
                rival_need_mib=need,
                grantable_before_rival_mib=row["grantable_mib"],
                page_bytes=pages,
                indexed_nonpage_bytes=indexed,
                revoked_mib=deficit,
                rival_output=reply["ok"],
                backed_bytes_before=pool["allocated"],
                backed_bytes_after=after["allocated"],
                reused_tokens=hit,
                extended_reused_tokens=repeat["trace"][0]["resources"]["prefix_hit_tokens"],
                same_next_token_output=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["models", "bases", "python", "output"]:
        parser.add_argument(arg, type=Path)
    parser.add_argument("--diffusion", action="store_true")
    a = parser.parse_args()
    a.output.write_text(
        json.dumps(
            replay(
                a.models.resolve(), a.bases.resolve(), a.python.resolve(), a.diffusion
            ),
            indent=2,
        )
        + "\n"
    )
