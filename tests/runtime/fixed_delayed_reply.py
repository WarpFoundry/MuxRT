"""Attempt an old CUDA result while a new worker owns the same plan and request ID."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from tests.integration.gpu_instance_isolation import wait_for_state
from tests.integration.service import ROOT, call
from tests.runtime.delayed_worker_reply import wait_file
from tests.runtime.package_checkpoints import serve


def replay(binary, python):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        package = root / "package"
        package.mkdir()
        worker = "worker.py"
        shutil.copyfile(ROOT / "tests/fixtures/late_cuda_reply.py", package / worker)
        contract = dict(name="scale", version=1)
        selected = {"forward": {"weights": "cuda-int32"}}
        target = dict(python_worker=worker, requires=["cuda"], worker_timeout_ms=5000,
                      resident_mib={"$device": 384}, work_mib={"$device": 32}, session_mib={},
                      stage_composition=dict(
                          stages={"forward": {"weights": dict(provider="cuda-int32", requires=contract)}},
                          providers={"cuda-int32": dict(offers=contract, devices=["cuda"])}))
        (package / "muxrt_model.json").write_text(json.dumps(dict(
            abi=1, model="projection", tasks=["pending", "score"], files=[worker], targets={"cuda": target})))
        env = dict(os.environ, MUXRT_TEST_CONTROL=str(root), MUXRT_CACHE=str(root / "cache"),
                   MUXRT_MODEL_PYTHON=str(python), MUXRT_CATALOG_TOOL=str(ROOT / "products/muxrt/tools/catalog.py"))
        config = dict(models=[dict(path=str(package), outside_pool_mib=192, prewarm=False)])
        with serve(root, config, env, binary=binary) as sock:
            plan, = call(sock, {"instances": True})["instances"]

            def job(task, value, ident):
                return call(sock, dict(id=ident, plan=plan, task=task, input=value))

            def grant():
                ledger = call(sock, {"resources": True})
                return [r["reserved_mib"] for r in ledger["owners"] if r["plan"] == plan and r["kind"] == "resident"]

            def state():
                instance = call(sock, {"instances": True})["instances"][plan]
                report = instance["load_report"]
                assert report and report["stage_bindings"] == selected, instance
                assert report["fixed_memory"]["receipt"]["boundary"]["sample"] == 2
                assert grant() == [report["fixed_memory"]["reserved_mib"]]
                return dict(pid=instance["host_cpu"]["pid"], state=instance["state"], fixed=report["fixed_memory"], stages=selected)

            assert job("score", 3, "warm")["ok"] == 6
            first = state()
            failed = job("pending", 3, "reused")
            assert "error" in failed and int((root / "lost").read_text()) == first["pid"]
            assert not Path(f"/proc/{first['pid']}").exists() and not grant()
            wait_for_state(sock, plan, lambda row: (row.get("recovery") or {}).get("retry_after_ms", 0) == 0)
            with ThreadPoolExecutor(1) as client:
                pending = client.submit(job, "pending", 7, "reused")
                try:
                    wait_file(root / "reply-attempt", 15)
                    pipe = (root / "reply-attempt").read_text()
                    assert pipe in {"closed", "written"}, pipe
                    replacement = state()
                    assert replacement["state"] == "busy"
                    assert replacement["pid"] != first["pid"]
                    assert replacement["fixed"]["reserved_mib"] == first["fixed"]["reserved_mib"]
                    assert not pending.done()
                finally:
                    (root / "finish").touch()
                response = pending.result()
            assert response["ok"] == 14 and job("score", 9, "after")["ok"] == 18
            assert grant() == [first["fixed"]["reserved_mib"]]
            call(sock, {"stop_model": plan})
            wait_for_state(sock, plan, lambda row: row["state"] == "unloaded")
            assert not grant()
            return dict(plan=plan, original=first, failure=failed, old_pipe=pipe, retired_output=6,
                        replacement=replacement, returned=response["ok"], followup=18, grants_after_stop=[])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "python", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(replay(args.binary.resolve(), args.python.absolute()), indent=2) + "\n")
