"""Lose a worker after its final DDIM step, then replay the outstanding chunk on the other device."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from tests.scheduler.device_headroom import catalog
from tests.runtime.package_checkpoints import job, serve
from tests.integration.gpu_instance_isolation import wait_for_state
from tests.integration.service import ROOT, call

INSTRUMENT = """
make_model = load_model

def load_model(context):
    import os
    import signal
    from pathlib import Path
    model = make_model(context)
    marker = context["plan"]["options"].get("kill_after_forward")
    if marker:
        advance = model.step
        def step(state):
            result = advance(state)
            if "output" in result and not Path(marker).exists():
                Path(marker).write_text(str(os.getpid()))
                os.kill(os.getpid(), signal.SIGKILL)
            return result
        model.step = step
    return model
"""


def service_fault(root, cfg, env, source, target, chunks, source_output, peer_output):
    def append(sock, ident, chunk):
        return call(sock, {"append_input": ident, "chunk": chunk})

    with serve(root, cfg, env) as sock:
        for ident, plan in (
            ("active", source),
            ("waiting", source),
            ("survivor", target),
        ):
            assert call(sock, dict(job(ident), plan=plan["id"]))["next_sequence"] == 0
        def workers():
            instances = call(sock, {"instances": True})["instances"]
            return {
                p["id"]: dict(pid=instances[p["id"]]["host_cpu"]["pid"],
                              stages=(instances[p["id"]].get("load_report") or {}).get("stage_bindings"),
                              fixed=(instances[p["id"]].get("load_report") or {}).get("fixed_memory"))
                for p in (source, target)
            }

        def grants():
            return {r["plan"]: r["reserved_mib"] for r in call(sock, {"resources": True})["owners"]
                    if r["kind"] == "resident"}

        before = workers()
        initial = grants()
        assert set(initial) == {source["id"], target["id"]}
        assert append(sock, "active", chunks[0])["next_sequence"] == 1
        active = append(sock, "active", chunks[1])
        late = append(sock, "waiting", chunks[0])
        assert active["error_kind"] == late["error_kind"] == "worker_failure"
        assert (
            active["last_boundary_next_sequence"]
            == active["unconfirmed_input_sequence"]
            == 1
        )
        assert (
            late["last_boundary_next_sequence"] == 0
            and "unconfirmed_input_sequence" not in late
        )
        assert grants() == {target["id"]: initial[target["id"]]}
        assert append(sock, "survivor", chunks[0])["next_sequence"] == 1
        assert append(sock, "survivor", chunks[1])["ok"] == peer_output
        wait_for_state(sock, source["id"], lambda row: (row.get("recovery") or {}).get("retry_after_ms", 0) == 0)
        assert call(sock, dict(job("replacement"), plan=source["id"]))["next_sequence"] == 0
        after = workers()
        assert after[source["id"]]["pid"] != before[source["id"]]["pid"]
        assert after[target["id"]] == before[target["id"]]
        for plan in (source, target):
            ident = plan["id"]
            assert after[ident]["stages"] == before[ident]["stages"]
            if plan.get("fixed_memory"):
                assert after[ident]["fixed"]["reserved_mib"] == initial[ident]
        stale = append(sock, "waiting", chunks[0])
        assert "error" in stale and grants() == initial
        assert append(sock, "replacement", chunks[0])["next_sequence"] == 1
        assert append(sock, "replacement", chunks[1])["ok"] == source_output
        return {
            "in_flight": active,
            "between_inputs": late,
            "peer_matches_control": True,
            "replacement_matches_control": True,
            "stale_append": stale,
            "workers_before": before,
            "workers_after": after,
            "restored_grants_mib": initial,
        }


def run(root, cfg, source, target):
    marker = root / "killed"
    report_path = root / "catalog.json"
    env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))
    lines = [
        job("stream"),
        {"sequence": 0, "end": False, "data": {"offset": [0.25, 0.5]}},
        {"sequence": 1, "end": True, "data": {"offset": [-0.25, 0.125]}},
    ]
    payload = "".join(json.dumps(row) + "\n" for row in lines)

    def execute(example, *args):
        output = subprocess.check_output(
            [ROOT / "target/release/examples" / example, report_path, *args],
            text=True,
            input=payload,
            env=env,
            timeout=40,
        )
        return [json.loads(row) for row in output.splitlines()]

    report_path.write_text(json.dumps(cfg))
    control = execute("stream_input", target["id"])
    original = execute("stream_input", source["id"])
    source["options"]["kill_after_forward"] = str(marker)
    report_path.write_text(json.dumps(cfg))
    try:
        observed = execute("recover_input", source["id"], target["id"], "4096")
        assert marker.exists() and not Path("/proc", marker.read_text()).exists()
        marker.unlink()
        fault = service_fault(
            root, cfg, env, source, target, lines[1:], original[-1]["ok"], control[-1]["ok"]
        )
    finally:
        del source["options"]["kill_after_forward"]
    assert marker.exists() and not Path("/proc", marker.read_text()).exists()
    assert [row.get("next_sequence") for row in observed[:2]] == [0, 1]
    assert len(observed) == 4 and [row["partial"] for row in observed[:2]] == [
        row["partial"] for row in original[:2]
    ]
    assert (
        observed[2]["recovered_at"] == 1
        and observed[2]["restore"]["payload_bytes"] == 10
    )
    assert observed[3]["ok"]["device"] == control[-1]["ok"]["device"]
    errors = {
        kind: max(
            abs(a - b)
            for a, b in zip(
                observed[3]["ok"]["latent"], seq[-1]["ok"]["latent"], strict=True
            )
        )
        for kind, seq in (("source", original), ("target", control))
    }
    assert max(errors.values()) < 0.002, errors
    return {
        "source": source["compute"],
        "target": target["compute"],
        "partial_outputs": [r["partial"] for r in observed[:2]],
        "next_sequences": [0, 1],
        "saved_bytes": [r["checkpoint_bytes"] for r in observed[:2]],
        "source_reaped": True,
        "replayed_chunk": 1,
        "service": fault,
        "output": observed[3]["ok"],
        "max_abs_error": errors,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("package", "python", "report"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--fixed", action="store_true", help="reserve both model instances for two simultaneous sessions")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package = root / "package"
        shutil.copytree(args.package, package)
        with (package / "muxrt_model.py").open("a") as f:
            f.write(INSTRUMENT)
        cfg = catalog(package, "--python", args.python, "--legacy-elastic")
        if args.fixed:
            for plan in cfg["plans"]:
                plan.update(max_sessions=2, fixed_memory={"outside_pool_mib": 192})
        plans = {p["compute"][0].split(":")[0]: p for p in cfg["plans"]}
        record = {}
        for src, dst in (("cuda", "npu"), ("npu", "cuda")):
            folder = root / src
            folder.mkdir()
            record[src + "-to-" + dst] = run(folder, cfg, plans[src], plans[dst])
        args.report.write_text(json.dumps(record, indent=2) + "\n")
