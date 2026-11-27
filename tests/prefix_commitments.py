"""A warm decision model competes with live Radix snapshots and unused KV capacity."""

import argparse
import json
import os
from pathlib import Path
import tempfile

from device_headroom import catalog, set_control, wait_domain
from package_checkpoints import serve
from service import call
from service_relocation import wait_for

MIB = 1 << 20


def replay(models, bases, python):
    config = catalog(
        models / "Qwen3.5-0.8B",
        models / "kev-0.8b",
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
    text, decision = config["plans"]
    (device,) = text["compute"]
    text["options"].update(
        kv_page_tokens=8,
        kv_pool_mib=64,
        prefix_cache_mib=104,
        prefix_share_scope="test",
    )
    text["resident_mib"][device] += 168
    config["prewarm"] = [text["id"], decision["id"]]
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
            wait_for(sock, decision["id"], "ready")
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
            need = decision["session_mib"][device] + decision["work_mib"][device]
            deficit = 8
            controlled = need + unbacked - deficit
            assert controlled - (64 * MIB - pages + MIB - 1) // MIB >= need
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
                model=decision["model"],
                trace=True,
                deadline_ms=15000,
                input=dict(
                    state="The parcel was delivered to Marie.",
                    question="Who received the parcel?",
                    options=["David", "Marie"],
                ),
            )
            reply = call(sock, req)
            assert reply["ok"]["option_index"] == 1
            life = reply["instance_lifecycle"][text["id"]]
            revoked = life["last_pool_revocation"]
            assert (
                revoked["requested_mib"] == revoked["revoked_mib"] == deficit
                and "last_unload" not in life
            )
            after = revoked["report"]["resident_pool_bytes"][device]
            assert (
                after["quota"] == pool["quota"] - deficit * MIB
                and after["allocated"] == pool["allocated"]
            )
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
            return dict(
                device=device,
                controlled_free_mib=controlled,
                decision_need_mib=need,
                grantable_before_decision_mib=row["grantable_mib"],
                page_bytes=pages,
                indexed_nonpage_bytes=indexed,
                revoked_mib=deficit,
                decision=reply["ok"],
                backed_bytes_before=pool["allocated"],
                backed_bytes_after=after["allocated"],
                reused_tokens=hit,
                same_next_token_output=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["models", "bases", "python", "output"]:
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    a.output.write_text(
        json.dumps(
            replay(a.models.resolve(), a.bases.resolve(), a.python.resolve()), indent=2
        )
        + "\n"
    )
