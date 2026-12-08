"""Compare a fixed plan's public shape budgets before profiling, after activation and on restart."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from tests.integration.service import ROOT, call
from tests.runtime.package_checkpoints import measured_service


MODEL = """import torch

def scale(weight, values):
    rows = torch.tensor(values, device=weight.device)
    workspace = rows[:, None].expand(-1, 1 << 19).contiguous()
    output = (workspace[:, -1] * weight).tolist()
    del workspace, rows
    torch.cuda.empty_cache()
    return output

def load(context):
    weight = torch.tensor(3, device="cuda")
    forward = context["stage_providers"]["scale"]["forward"]

    def predict(task, data):
        return forward(weight, data["rows"])

    predict.bind_stages = lambda selected: selected
    return predict
"""


def replay(root, python, binary):
    package = root / "package"
    package.mkdir()
    (package / "model.py").write_text(MODEL)
    (package / "alternative.py").write_text("raise AssertionError('inactive provider imported')\n")
    contract = dict(name="scale", version=1)
    selected = {"scale": {"forward": "torch"}}
    offer = dict(offers=contract, devices=["cuda"])
    target = dict(files=["model.py"],
                  stage_composition=dict(stages={"scale": {"forward": dict(requires=contract, provider="torch")}},
                                         providers={"torch": offer, "alternative": offer}),
                  stage_entrypoints={"torch": "model:scale", "alternative": "alternative:scale"},
                  resident_mib={"$device": 512}, work_mib={"$device": 128}, session_mib={},
                  input_workspace={"apply": {"array": "/rows", "tiers": [
                      {"max_items": 4, "work_mib": {"$device": 4}},
                      {"max_items": 8, "work_mib": {"$device": 8}},
                  ]}},
                  memory_profile={"margin_percent": 0, "cases": [
                      {"task": "apply", "inputs": [{"rows": list(range(24))}]}
                  ]})
    manifest = dict(abi=1, model="scale", entrypoint="model:load", tasks=["apply"],
                    files=["model.py", "alternative.py"], targets={"cuda": target})
    (package / "muxrt_model.json").write_text(json.dumps(manifest))
    deployment = dict(models=[dict(path=str(package), prewarm=False, max_sessions=1, outside_pool_mib=192)])
    env = dict(os.environ, MUXRT_MODEL_PYTHON=str(python), MUXRT_CACHE=str(root / "cache"),
               MUXRT_CATALOG_TOOL=str(ROOT / "products/muxrt/tools/catalog.py"))
    records = []
    for source in ("measured", "cache"):
        with measured_service(root, deployment, env, binary=binary) as (sock, digest):
            (plan, description), = call(sock, {"models": True})["plans"].items()
            assert description["stage_bindings"] == selected
            before = description["input_workspace"]["apply"]
            if source == "measured":
                device, = before["tiers"][0]["work_mib"]
                declared = {"array": "/rows", "tiers": [{"max_items": n, "work_mib": {device: n}} for n in (4, 8)]}
                assert before == declared
            else:
                assert before == records[0]["after"]
            reply = call(sock, dict(id="scale", task="apply", plan=plan, input={"rows": [3, 7]}, trace=True))
            assert reply.get("ok") == [9, 21], reply
            instance = call(sock, {"instances": True})["instances"][plan]
            assert instance["load_report"]["stage_bindings"] == selected
            profile = instance["lifecycle"]["memory_profile"]
            assert profile["source"] == source
            floor = profile["forward_extra_mib"]
            assert floor > max(t["work_mib"][device] for t in declared["tiers"]), profile
            after = call(sock, {"models": True})["plans"][plan]["input_workspace"]["apply"]
            expected = dict(declared, tiers=[dict(t, work_mib={device: max(t["work_mib"][device], floor)})
                                            for t in declared["tiers"]])
            assert after == expected
            fixed = instance["load_report"]["fixed_memory"]
            assert fixed["receipt"]["backed_bytes"] > 0
            assert instance["work_mib"] == {} and instance["resident_mib"] == fixed["reserved_mib"]
            records.append(dict(source=source, before=before, after=after, measured_forward_mib=floor,
                                fixed_grant=fixed["reserved_mib"], output=reply["ok"]))
    return dict(controller_sha256=digest, device=device, bindings=selected, starts=records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("python", "binary", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    with TemporaryDirectory() as directory:
        record = replay(Path(directory), args.python.absolute(), args.binary.resolve())
    args.output.write_text(json.dumps(record, indent=2) + "\n")
