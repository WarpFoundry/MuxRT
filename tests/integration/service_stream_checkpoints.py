"""Save and resume live service streams across a real worker exit, without client resubmission."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from tests.scheduler.device_headroom import catalog
from tests.runtime.package_checkpoints import job, serve
from tests.integration.service import call

FAULT = """
instantiate = load_model
def load_model(context):
    import os, signal
    from pathlib import Path
    model = instantiate(context)
    marker = context["plan"]["options"].get("fail_once")
    if marker:
        advance = model.step
        def step(state):
            result = advance(state)
            if "output" in result and Path(marker).exists():
                Path(marker).unlink()
                Path(marker+".pid").write_text(str(os.getpid()))
                os.kill(os.getpid(),signal.SIGKILL)
            return result
        model.step = step
    return model
"""


def feed(sock, ident, seq):
    return call(
        sock,
        {
            "append_input": ident,
            "chunk": {
                "sequence": seq,
                "end": seq == 1,
                "data": {"offset": [0.25, 0.5] if seq == 0 else [-0.25, 0.125]},
            },
        },
        timeout=20,
    )


def run(directory, config, plan, peer):
    directory.mkdir()
    marker = directory / "fail"
    plan["options"]["fail_once"] = str(marker)
    env = os.environ | {"MUXRT_CACHE": str(directory / "cache")}

    def start(sock, ident, p, **params):
        return call(
            sock, dict(job(ident), plan=p["id"], trace=True, **params), timeout=20
        )

    with serve(directory, config, env) as sock:
        controls = {}
        for p in (plan, peer):
            start(sock, "control", p)
            feed(sock, "control", 0)
            controls[p["id"]] = feed(sock, "control", 1)["ok"]
        start(sock, "peer", peer)
        small = start(sock, "small", plan, stream_checkpoint_bytes=1)
        assert small["await_input"] and not small["checkpoint"]["saved"], small
        assert call(sock, {"cancel": "small"}).get("error") is None
        for ident in ("active", "waiting"):
            response = start(sock, ident, plan, stream_checkpoint_bytes=4096)
            assert response["checkpoint"]["saved"] and response["next_sequence"] == 0, (
                response
            )
        before = feed(sock, "active", 0)
        assert before["next_sequence"] == 1 and before["checkpoint"]["saved"], before
        owners = call(sock, {"resources": True})["owners"]
        images = {
            o["request"]: o["reserved_mib"]
            for o in owners
            if o["kind"] == "stream_checkpoint"
        }
        assert images == {k: {"cpu:0": 1} for k in ("active", "waiting")}, images
        marker.touch()
        final = feed(sock, "active", 1)
        assert final.get("ok") == controls[plan["id"]], final
        assert not Path("/proc", Path(str(marker) + ".pid").read_text()).exists()
        parked = call(sock, {"resources": True})["owners"]
        assert any(
            o["kind"] == "host_checkpoint" and o["request"] == "waiting" for o in parked
        ), parked
        middle = feed(sock, "waiting", 0)
        assert middle["next_sequence"] == 1 and middle["checkpoint"]["saved"], middle
        recovered = feed(sock, "waiting", 1)
        assert recovered.get("ok") == controls[plan["id"]], recovered
        feed(sock, "peer", 0)
        assert feed(sock, "peer", 1)["ok"] == controls[peer["id"]]
        for row in (final, recovered):
            assert [t["phase"] for t in row["trace"]].count("stream_recovery") == 1, row
            assert [t["phase"] for t in row["trace"]].count("restore") == 1, row
        assert not any(
            o.get("request") for o in call(sock, {"resources": True})["owners"]
        )
    del plan["options"]["fail_once"]
    return {
        "device": plan["compute"],
        "underfunded": small["checkpoint"],
        "published": before["checkpoint"],
        "saved_owners": images,
        "source_reaped": True,
        "healthy_peer_matches": True,
        "final": final["ok"],
        "in_flight_trace": [t["phase"] for t in final["trace"]],
        "waiting_trace": [t["phase"] for t in recovered["trace"]],
        "remaining_request_owners": 0,
    }


def warm_alternate(directory, config, source, target):
    directory.mkdir()
    marker = directory / "fail"
    source["options"]["fail_once"] = str(marker)
    env = os.environ | {"MUXRT_CACHE": str(directory / "cache")}
    target["load_ms"] = 5000
    with serve(directory, config, env) as sock:
        # Expose the flexible session to a warm source first; warm the standby only after binding.
        controls = {}
        for plan in [source, target]:
            control = call(sock, dict(job("control"), plan=plan["id"]))
            assert control["next_sequence"] == 0
            feed(sock, "control", 0)
            controls[plan["id"]] = feed(sock, "control", 1)["ok"]
            if plan is source:
                start = call(
                    sock,
                    dict(job("flexible"), trace=True, stream_checkpoint_bytes=4096),
                )
                assert start["checkpoint"]["saved"]
        middle = feed(sock, "flexible", 0)
        assert middle["next_sequence"] == 1 and middle["checkpoint"]["saved"]
        marker.touch()
        final = feed(sock, "flexible", 1)
        assert final["plan"] == target["id"], final
        assert final["trace"][0]["plan"] == source["id"]
        assert not Path("/proc", Path(str(marker) + ".pid").read_text()).exists()
        errors = {
            ref: max(
                abs(a - b)
                for a, b in zip(
                    final["ok"]["latent"], controls[plan["id"]]["latent"], strict=True
                )
            )
            for ref, plan in (("source", source), ("target", target))
        }
        assert max(errors.values()) < 0.002, errors
        assert not any(
            o.get("request") for o in call(sock, {"resources": True})["owners"]
        )
    del source["options"]["fail_once"]
    return {
        "source": source["compute"],
        "target": target["compute"],
        "max_abs_error": errors,
        "output": final["ok"],
        "phases": [t["phase"] for t in final["trace"]],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("package", "python", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package = root / "package"
        shutil.copytree(args.package, package)
        with (package / "muxrt_model.py").open("a") as code:
            code.write(FAULT)
        config = catalog(package, "--python", args.python)
        plans = {p["compute"][0].split(":")[0]: p for p in config["plans"]}
        report = {
            key: run(root / key, config, p, plans["npu" if key == "cuda" else "cuda"])
            for key, p in plans.items()
        }
        for key, p in plans.items():
            report[key]["warm_alternate"] = warm_alternate(
                root / (key + "-alternate"),
                config,
                p,
                plans["npu" if key == "cuda" else "cuda"],
            )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
