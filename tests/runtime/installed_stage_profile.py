"""Recalibrate an unchanged model release when its installed runner changes."""

import argparse
import json
import os
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory

from tests.integration.service import ROOT, call
from tests.runtime.package_checkpoints import serve


def trial(root, python, binary, *, helper=False, opaque_probe=False):
    package = root / "package"
    package.mkdir()
    (package / "model.py").write_text("def load(context): return 2\n")
    installed = root / "extensions"
    module = installed / "installed_projection"
    module.mkdir(parents=True)
    (module / "__init__.py").write_text("")
    contract = dict(name="projection", version=1)
    target = dict(resident_mib={"$device": 512}, work_mib={"$device": 128}, session_mib={},
                  task_runner=dict(source="installed", entrypoint="installed_projection.runner:attach"),
                  memory_profile=dict(cases=[dict(task="project", inputs=[[3]])]),
                  stage_composition=dict(stages={"project": {"forward": dict(requires=contract, provider="gpu")}},
                                         providers={"gpu": dict(offers=contract, devices=["cuda"])}))
    if helper:
        target["memory_profile"]["python_modules"] = ["installed_projection.storage"]
    spec = dict(abi=1, model="projection", entrypoint="model:load", tasks=["project"],
                files=["model.py"], targets={"cuda": target})
    (package / "muxrt_model.json").write_text(json.dumps(spec))
    deployment = {"models": [dict(path=str(package), outside_pool_mib=192, prewarm=False)]}
    env = dict(os.environ, MUXRT_MODEL_PYTHON=str(python), MUXRT_CATALOG_TOOL=str(ROOT / "tools/catalog.py"),
               MUXRT_CACHE=str(root / "cache"), PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join([str(installed), os.environ.get("PYTHONPATH", "")]))
    if opaque_probe:
        launcher = root / "worker"
        launcher.write_text(
            "#!/bin/sh\n"
            "case \"$1\" in */python_identity.py) echo '{\"runtime\":\"static\"}'; exit 0;; esac\n"
            f"exec {shlex.quote(str(python))} \"$@\"\n"
        )
        launcher.chmod(0o755)
        env["MUXRT_MODEL_PYTHON"] = str(launcher)
    rows = []
    for size in (1, 1, 64 << 20, 64 << 20):
        if helper:
            (module / "storage.py").write_text(f"SIZE = {size}\n")
        allocation = "from .storage import SIZE" if helper else f"SIZE = {size}"
        (module / "runner.py").write_text(f"""import torch
{allocation}

def attach(weight, context, options):
    table = None
    def bind(selected):
        nonlocal table
        table = torch.full((SIZE,), weight, device="cuda", dtype=torch.int8)
        return selected
    def predict(task, values):
        return [int(table[0].item()) * x for x in values]
    predict.bind_stages = bind
    return predict
""")
        with serve(root, deployment, env, binary=binary) as sock:
            (plan,) = call(sock, {"models": True})["plans"]
            reply = call(sock, dict(id="one", plan=plan, task="project", input=[3]))
            assert reply.get("ok") == [6], reply
            state = call(sock, {"instances": True})["instances"][plan]
            record = state["lifecycle"]["memory_profile"]
            rows.append(dict(plan=plan, bytes=size, source=record["source"], key=record["key"],
                             tensor_bytes=record["load"]["tensor_bytes"], output=reply["ok"]))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("python", "binary", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--helper", action="store_true", help="change only an installed dependency of the entry module")
    cli.add_argument("--opaque-probe", action="store_true", help="report runtime version without adapter fingerprints")
    args = cli.parse_args()
    with TemporaryDirectory() as tmp:
        rows = trial(Path(tmp), args.python.absolute(), args.binary.resolve(), helper=args.helper, opaque_probe=args.opaque_probe)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    assert len({r["plan"] for r in rows}) == 1
    if args.opaque_probe:
        assert all(r["source"] == "measured" for r in rows), rows
    else:
        assert [r["source"] for r in rows] == ["measured", "cache", "measured", "cache"], rows
        assert rows[0]["key"] == rows[1]["key"] != rows[2]["key"] == rows[3]["key"]
    assert rows[2]["tensor_bytes"] - rows[0]["tensor_bytes"] >= (63 << 20)
