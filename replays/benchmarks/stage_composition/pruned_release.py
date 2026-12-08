"""Replay the archived pruned INT8 release, including its top-128 distribution."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import serve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "worker", "binary", "reference", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prior = json.loads(args.reference.read_text())
    protocol = json.loads(
        (ROOT / "replays/evidence/4b/external-model-packages.json").read_text()
    )
    deployment = dict(models=[dict(path=str(args.package.resolve()), prewarm=False)])
    env = dict(
        os.environ,
        MUXRT_CATALOG_TOOL=str(ROOT / "src/products/muxrt/tools/catalog.py"),
        MUXRT_MODEL_PYTHON=str(args.worker.resolve()),
    )
    rows = []
    with (
        TemporaryDirectory() as tmp,
        serve(Path(tmp), deployment, env, binary=args.binary.resolve()) as sock,
    ):
        plans = call(sock, {"models": True})["plans"]
        (plan,) = plans
        assert protocol["release"] in plan, (plan, protocol["release"])
        model = json.loads((args.package / "muxrt_model.json").read_text())["model"]
        cases = [("chat", "chat_request")] * 6 + [("next-token", "next_token_request")]
        for i, ((task, key), old) in enumerate(zip(cases, prior, strict=True)):
            start = perf_counter()
            response = call(
                sock,
                dict(
                    id=str(i), model=model, task=task, input=protocol["workload"][key]
                ),
            )
            elapsed = perf_counter() - start
            assert response.get("ok") == old["output"], (i, response)
            rows.append(dict(seconds=elapsed, output=response["ok"]))
    args.output.write_text(
        json.dumps(
            dict(
                plan=plan,
                rows=rows,
                warm_median_s=median(r["seconds"] for r in rows[1:6]),
                reference_warm_median_s=median(r["seconds"] for r in prior[1:6]),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
