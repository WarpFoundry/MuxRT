"""Reject an unusable shape provider while a sibling release serves its original grant."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .release_files import write_release
from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import measured_service


def trial(package, worker, binary):
    with TemporaryDirectory(dir=package.parent) as tmp:
        root = Path(tmp)
        spec = json.loads((package / "muxrt_model.json").read_bytes())
        target = spec["targets"]["cuda"]
        bad_shape = [8 * target["max_sessions"] + 1, 32]
        target["worker_options"]["extra_graph_shapes"].append(bad_shape)
        invalid = root / "invalid"
        write_release(package, invalid, spec, target, {})
        dep = root / "deployment.json"
        dep.write_text(json.dumps(dict(models=[dict(path=str(p), prewarm=False, outside_pool_mib=192)
                                             for p in (package, invalid)])))
        env = dict(os.environ, MUXRT_MODEL_PYTHON=str(worker), MUXRT_CACHE=str(root / "cache"),
                   MUXRT_CATALOG_TOOL=str(ROOT / "src/products/muxrt/tools/catalog.py"))
        catalog = json.loads(subprocess.check_output([binary, "resolve", dep], env=env))
        assert len(catalog["plans"]) == 2
        good, bad = sorted(catalog["plans"], key=lambda p: bad_shape in p["options"]["extra_graph_shapes"])
        assert good["model"] == bad["model"] and good["id"] != bad["id"]
        request = dict(task="embedding", input=dict(texts=["模型加载"], return_usage=True))
        with measured_service(root, catalog, env, binary=binary) as (sock, digest):
            initial = call(sock, dict(request, id="before", plan=good["id"]))
            assert "ok" in initial, initial
            def instances():
                return call(sock, {"instances": True})["instances"]
            before = instances()[good["id"]]
            refused = call(sock, dict(request, id="invalid", plan=bad["id"]))
            assert "error" in refused, refused
            state = instances()
            failure = state[bad["id"]]["lifecycle"]["last_failure"]["error"]
            assert "capture shape exceeds the embedding input envelope" in failure, failure
            after = call(sock, dict(request, id="after", plan=good["id"]))
            assert after["ok"] == initial["ok"]
            healthy = instances()[good["id"]]
            assert healthy["host_cpu"]["pid"] == before["host_cpu"]["pid"]
            assert healthy["state"] == "ready"
            grant = healthy["load_report"]["fixed_memory"]
            assert grant == before["load_report"]["fixed_memory"]
            return dict(controller_sha256=digest, healthy_plan=good["id"], refused_plan=bad["id"],
                        failure=failure, same_worker=True, same_output=True, fixed_grant=grant,
                        invalid_shape=bad_shape)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "worker", "binary", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    receipt = trial(args.package.resolve(), args.worker.absolute(), args.binary.resolve())
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
