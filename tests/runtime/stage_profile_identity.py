"""Keep deployment intent fixed while changing the bound provider and its immutable weights."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from tests.integration.service import ROOT, call
from tests.runtime.package_checkpoints import serve

MODEL = """import torch

def load(context):
    def predict(task, values):
        return [int(weights[0].item()) * value for value in values]

    def bind(selected):
        nonlocal weights
        provider = selected["project"]["weights"]
        count = {"compact": 1, "expanded": 64 << 20}[provider]
        value = int((context["root"] / "scale").read_text())
        weights = torch.full((count,), value, dtype=torch.int8, device="cuda")
        return {"project": {"weights": provider}}

    weights = None
    predict.bind_stages = bind
    return predict
"""


def trial(root, python, binary):
    package = root / "package"
    package.mkdir()
    (package / "model.py").write_text(MODEL)
    contract = {"name": "scale-table", "version": 1}
    slot = {"requires": contract, "provider": "compact"}
    target = dict(
        resident_mib={"$device": 512},
        work_mib={"$device": 128},
        session_mib={},
        memory_profile=dict(
            margin_percent=25, cases=[dict(task="project", inputs=[[2, 4]])]
        ),
        stage_composition=dict(
            stages={"project": {"weights": slot}},
            providers={
                id: dict(offers=contract, devices=["cuda"])
                for id in ("compact", "expanded")
            },
        ),
    )
    spec = dict(
        abi=1,
        model="projection",
        tasks=["project"],
        files=["model.py", "scale"],
        entrypoint="model:load",
        targets={"cuda": target},
    )
    deployment = {
        "models": [dict(path=str(package), outside_pool_mib=192, prewarm=False)]
    }
    env = dict(
        os.environ,
        MUXRT_MODEL_PYTHON=str(python),
        MUXRT_CATALOG_TOOL=str(ROOT / "products/muxrt/tools/catalog.py"),
        MUXRT_CACHE=str(root / "cache"),
    )
    rows = []
    for provider, value in (
        ("compact", 2),
        ("compact", 2),
        ("expanded", 2),
        ("expanded", 3),
        ("expanded", 3),
    ):
        slot["provider"] = provider
        (package / "muxrt_model.json").write_text(json.dumps(spec))
        (package / "scale").write_text(str(value))
        with serve(root, deployment, env, binary=binary) as sock:
            (plan_id,) = call(sock, {"models": True})["plans"]
            reply = call(
                sock,
                dict(id="sample", model="projection", task="project", input=[2, 4]),
            )
            instance = call(sock, {"instances": True})["instances"][plan_id]
            assert reply.get("ok") == [2 * value, 4 * value], (reply, instance)
            report = instance["lifecycle"]["memory_profile"]
            assert instance["load_report"]["stage_bindings"] == {
                "project": {"weights": provider}
            }
            assert instance["state"] == "ready"
            rows.append(
                dict(
                    provider=provider,
                    weight=value,
                    revision=plan_id.split("@")[1],
                    key=report["key"],
                    source=report["source"],
                    tensor_bytes=report["load"]["tensor_bytes"],
                    load_peak_mib=report["load_peak_mib"],
                    output=reply["ok"],
                )
            )
    assert [r["source"] for r in rows] == [
        "measured",
        "cache",
        "measured",
        "measured",
        "cache",
    ], rows
    for field in ("key", "revision"):
        a, b, c, d, e = (r[field] for r in rows)
        assert a == b and d == e and len({a, c, d}) == 3
    assert rows[2]["tensor_bytes"] - rows[0]["tensor_bytes"] >= (63 << 20)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("python", "binary", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    with TemporaryDirectory() as tmp:
        rows = trial(Path(tmp), args.python.absolute(), args.binary.resolve())
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
