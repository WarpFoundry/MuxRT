"""Overlap two real session moves on independent accelerator queues sharing host staging."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import tempfile

from tests.scheduler.deadline_outcomes import wait_for
from tests.scheduler.device_headroom import catalog
from tests.runtime.package_checkpoints import job, serve
from tests.integration.service import ROOT, call

# Hold a real restore after export so the second move can run on the other queue.
GATE = """
original_load = load_model
def load_model(context):
    from pathlib import Path
    import time
    sampler = original_load(context)
    path = context["plan"]["options"].get("restore_gate")
    if path:
        gate = Path(path)
        original_read = sampler.read_checkpoint
        def read(task, stream):
            if gate.exists():
                gate.with_suffix(".entered").touch()
                until = time.monotonic() + 10
                while gate.exists():
                    if time.monotonic() >= until:
                        raise TimeoutError("test gate")
                    time.sleep(.002)
            delay = gate.with_suffix(".delay")
            if delay.exists():
                time.sleep(float(delay.read_text()) / 1000)
            return original_read(task, stream)
        sampler.read_checkpoint = read
    return sampler
"""


def finish(sock, ident):
    response = call(
        sock,
        {
            "append_input": ident,
            "chunk": {"sequence": 0, "end": True, "data": {"offset": [0, 0]}},
        },
    )
    assert "ok" in response, response
    return response


def replay(root, package, python, baseline):
    source = root / "model"
    shutil.copytree(package, source)
    with (source / "muxrt_model.py").open("a") as f:
        f.write(GATE)
    cfg = catalog(source, "--python", python)
    devices = {p["compute"][0].split(":")[0]: p for p in cfg["plans"]}
    gates = {dev: root / dev for dev in ("cuda", "npu")}
    plans = []
    for dev, gate in gates.items():
        plan = devices[dev]
        plans.extend(
            [
                dict(plan, model=dev, id=dev + "-from", step_ms=1),
                dict(
                    plan,
                    model=dev,
                    id=dev + "-to",
                    step_ms=500,
                    options=plan["options"] | {"restore_gate": str(gate)},
                ),
            ]
        )
    cfg.update(plans=plans, prewarm=[p["id"] for p in plans])
    npu = devices["npu"]["compute"][0]
    busy = Path("/sys/bus/pci/devices") / npu.split(":", 1)[1] / "npu_busy_time_us"

    checks = {}
    with serve(root, cfg, os.environ | {"MUXRT_CACHE": str(root / "cache")}) as sock:

        def open_session(dev, ident):
            response = call(
                sock, job(ident) | {"model": dev, "devices": devices[dev]["compute"]}
            )
            assert response.get("partial") == {"completed_noise_steps": 1}, response
            owners = call(sock, {"resources": True})["owners"]
            assert any(
                o.get("request") == ident and o.get("plan") == dev + "-from"
                for o in owners
            )

        def move(dev, ident, budget):
            return call(
                sock, {"relocate": ident, "target": dev + "-to", "staging_mib": budget}
            )

        def check(dev, ident, expected_peak, success):
            start = int(busy.read_text())
            row = finish(sock, ident)
            delta = int(busy.read_text()) - start
            assert row["ok"] == reference[dev] and row["plan"] == dev + (
                "-to" if success else "-from"
            )
            if dev == "npu":
                assert delta > 0
            (event,) = [t for t in row["trace"] if t["phase"] == "relocate"]
            resources = event["resources"]
            assert (
                resources["peak_host_staging_ops"] == expected_peak
                and resources["restored"] == success
            )
            return dict(
                plan=row["plan"],
                peak=expected_peak,
                move_ms=event["ms"],
                restored=success,
                latent=row["ok"]["latent"],
                **({"npu_busy_us": delta} if dev == "npu" else {}),
            )

        reference = {}
        for dev in gates:
            open_session(dev, "control-" + dev)
            reference[dev] = finish(sock, "control-" + dev)["ok"]
        for first, second, budget in (("cuda", "npu", 1), ("npu", "cuda", 0)):
            gate = gates[first]
            first_id, second_id = "held-" + first, "peer-" + second
            open_session(first, first_id)
            open_session(second, second_id)
            gate.touch()
            with ThreadPoolExecutor(1) as pool:
                held = pool.submit(move, first, first_id, 1)
                try:
                    wait_for(gate.with_suffix(".entered").exists, bool)
                    reply = move(second, second_id, budget)
                    if budget:
                        assert (
                            reply.get("destination", {}).get("payload_bytes") == 10
                        ), reply
                    else:
                        assert "error" in reply, reply
                    (owner,) = [
                        o
                        for o in call(sock, {"resources": True})["owners"]
                        if o["kind"] == "transfer"
                    ]
                    assert (
                        owner["request"] == first_id
                        and owner["peak_host_staging_ops"] == 2
                    )
                finally:
                    gate.unlink(missing_ok=True)
                assert held.result().get("destination", {}).get("payload_bytes") == 10
            checks[first_id] = check(first, first_id, 2, True)
            checks[second_id] = check(second, second_id, 2, bool(budget))
        for dev in gates:
            ident = "solo-" + dev
            open_session(dev, ident)
            assert move(dev, ident, 1).get("destination", {}).get("payload_bytes") == 10
            checks[ident] = check(dev, ident, 1, True)
        assert all(
            o["kind"] == "resident" for o in call(sock, {"resources": True})["owners"]
        )
    routing = {}
    for label, binary in (
        ("baseline", baseline),
        ("current", ROOT / "target/release/muxrt"),
    ):
        if binary:
            routing[label] = pressure_route(
                root / label, cfg, reference, binary.resolve(), label
            )
    parks = park_while_moving(root / "park", cfg, reference)
    return dict(
        parking=parks,
        devices={k: devices[k]["compute"] for k in gates},
        reference=reference,
        checks=checks,
        routing=routing,
    )


def pressure_route(folder, base, reference, binary, label):
    folder.mkdir()
    src, local, npu, npu_target = base["plans"]
    (device,) = src["compute"]
    candidates = ["replica-a", "replica-b"]
    replicas = [
        dict(
            local,
            id=name,
            step_ms=i + 2,
            load_ms=5000,
            options=local["options"] | {"restore_gate": str(folder / name)},
        )
        for i, name in enumerate(candidates)
    ]
    gate = folder / "held-npu"
    npu_target = dict(
        npu_target, options=npu_target["options"] | {"restore_gate": str(gate)}
    )
    fg = dict(src, id="front", model="front")
    cfg = dict(
        base,
        plans=[src, *replicas, npu, npu_target, fg],
        prewarm=[src["id"], npu["id"]],
        devices=base["devices"] | {device: 1250},
    )
    env = os.environ | {
        "MUXRT_POLICY": "interactive",
        "MUXRT_CACHE": str(folder / "cache"),
    }
    with serve(folder, cfg, env, binary=binary) as sock:

        def hold(ident, model="cuda", plan=None):
            req = dict(job(ident), model=model)
            if plan:
                req["plan"] = plan
            row = call(sock, req)
            assert row.get("partial") == {"completed_noise_steps": 1}, row

        def move(ident, dest):
            row = call(sock, {"relocate": ident, "target": dest, "staging_mib": 1})
            assert row.get("destination", {}).get("payload_bytes") == 10, row

        def record(mode, delays):
            costs = {}
            for dest, delay in zip(candidates, delays, strict=True):
                (folder / dest).with_suffix(".delay").write_text(str(delay))
                ident = mode + dest
                move(ident, dest)
                row = finish(sock, ident)
                assert row["ok"] == reference["cuda"]
                (event,) = [t for t in row["trace"] if t["phase"] == "relocate"]
                costs[dest] = event["ms"]
            return costs

        # Open movable sessions on the source before loading either alternative.
        for ident in [
            "mobile",
            *(mode + dest for mode in ("solo", "busy") for dest in candidates),
        ]:
            hold(ident)
        for dest in candidates:
            hold("pinned-" + dest, plan=dest)
        hold("peer", "npu")
        hold("pinned-npu", "npu", npu_target["id"])
        solo = record("solo", [180, 0])
        with ThreadPoolExecutor(1) as pool:
            gate.touch()
            held = pool.submit(move, "peer", npu_target["id"])
            try:
                wait_for(gate.with_suffix(".entered").exists, bool)
                overlap = record("busy", [0, 220])
                row = call(
                    sock,
                    dict(
                        job("priority"),
                        model="front",
                        plan="front",
                        task="sample-latent",
                        priority=10,
                    ),
                )
                assert row.get("ok") == reference["cuda"], row
                choice = row["instance_lifecycle"][src["id"]]["last_replica_choice"]
            finally:
                gate.unlink(missing_ok=True)
            held.result()
        mobile = finish(sock, "mobile")
        assert mobile["ok"] == reference["cuda"]
        (event,) = [t for t in mobile["trace"] if t["phase"] == "relocate"]
        assert mobile["plan"] == choice["selected"]
        assert (
            solo[candidates[1]] < solo[candidates[0]]
            and overlap[candidates[0]] < overlap[candidates[1]]
        )
        if label == "current":
            assert (
                choice["staging_load"] == "overlapping"
                and choice["selected"] == candidates[0]
            )
            assert (
                choice["group_transfer_ms"] == overlap
                and event["resources"]["peak_host_staging_ops"] == 2
            )
        else:
            assert choice["selected"] == candidates[1]
        for dest in candidates:
            assert finish(sock, "pinned-" + dest)["ok"] == reference["cuda"]
        for ident in ("peer", "pinned-npu"):
            assert finish(sock, ident)["ok"] == reference["npu"]
        assert all(
            o["kind"] == "resident" for o in call(sock, {"resources": True})["owners"]
        )
    return dict(
        solo_ms=solo,
        overlap_ms=overlap,
        gpu_limit_mib=1250,
        forecast=choice,
        chosen_move_ms=event["ms"],
        foreground_elapsed_ms=row["elapsed_ms"],
        foreground_and_restored_outputs_verified=True,
    )


def park_while_moving(folder, base, reference):
    folder.mkdir()
    src, _, npu, target = base["plans"]
    (device,) = src["compute"]
    gate = folder / "npu-gate"
    target = dict(target, options=target["options"] | {"restore_gate": str(gate)})
    fg = dict(src, id="front", model="front")
    cfg = dict(
        base,
        plans=[src, npu, target, fg],
        prewarm=[src["id"], npu["id"], target["id"]],
        devices=base["devices"] | {device: 480},
    )
    rows = {}
    with serve(folder, cfg, os.environ | {"MUXRT_CACHE": str(folder / "cache")}) as sock:

        def park_restore(ident, peak):
            first = call(sock, job(ident) | {"model": "cuda"})
            assert "partial" in first, first
            front = call(
                sock,
                dict(
                    job("priority-" + ident),
                    model="front",
                    plan="front",
                    task="sample-latent",
                    priority=10,
                ),
            )
            assert front.get("ok") == reference["cuda"], front
            result = finish(sock, ident)
            assert result["ok"] == reference["cuda"]
            events = {
                r["phase"]: r
                for r in result["trace"]
                if r["phase"] in ("park", "restore")
            }
            assert set(events) == {"park", "restore"}
            assert all(
                r["resources"]["peak_host_staging_ops"] == peak for r in events.values()
            )
            return {
                name: dict(
                    ms=r["ms"],
                    peak=r["resources"]["peak_host_staging_ops"],
                    checkpoint_bytes=r["resources"]["checkpoint_bytes"],
                )
                for name, r in events.items()
            }

        gate.touch()
        assert "partial" in call(sock, job("peer") | {"model": "npu"})
        with ThreadPoolExecutor(1) as pool:
            held = pool.submit(
                call, sock, dict(relocate="peer", target=target["id"], staging_mib=1)
            )
            try:
                wait_for(gate.with_suffix(".entered").exists, bool)
                rows["overlapping"] = park_restore("moving", 2)
            finally:
                gate.unlink(missing_ok=True)
            assert held.result().get("destination", {}).get("payload_bytes") == 10
        assert finish(sock, "peer")["ok"] == reference["npu"]
        rows["solo"] = park_restore("alone", 1)
        costs = call(sock, {"instances": True})["instances"][src["id"]]["lifecycle"][
            "park_costs"
        ]
        assert all(
            costs[k]["ms"] == rows[k]["park"]["ms"] for k in ("overlapping", "solo")
        )
        assert all(
            o["kind"] == "resident" for o in call(sock, {"resources": True})["owners"]
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package", type=Path)
    p.add_argument("python")
    p.add_argument("result", type=Path)
    p.add_argument("--baseline", type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        args.result.write_text(
            json.dumps(
                replay(Path(tmp), args.package, args.python, args.baseline), indent=2
            )
            + "\n"
        )
