"""Check embedding accuracy across captured shapes, eager fallback and repeated replays."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from tests.integration.four_gpu_tasks import EVIDENCE
from tests.integration.service import ROOT, call
from tests.runtime.package_checkpoints import serve


def check(legacy, staged, worker, binary):
    with TemporaryDirectory() as folder:
        root = Path(folder)
        deployment = dict(
            models=[
                dict(path=str(package.resolve()), prewarm=False, outside_pool_mib=192)
                for package in (legacy, staged)
            ]
        )
        env = dict(
            os.environ,
            MUXRT_CATALOG_TOOL=str(ROOT / "products/muxrt/tools/catalog.py"),
            MUXRT_CACHE=str(root / "cache"),
            MUXRT_MODEL_PYTHON=str(worker.resolve()),
            OMP_NUM_THREADS="4",
        )
        texts = json.loads((EVIDENCE / "reference.json").read_text())["embedding"][
            "text"
        ]
        samples = [
            texts,
            ["今天的天气很好。"],
            ["文本", "不同词", "short", "another"],
            ["长文本" * 30],
            ["句子"] * 8,
            list(reversed(texts)),
            texts,
        ]
        with serve(root, deployment, env, binary=binary.resolve()) as sock:
            plans = call(sock, {"models": True})["plans"]
            (base,) = (p for p, item in plans.items() if not item.get("stage_bindings"))
            (graph,) = (p for p, item in plans.items() if item.get("stage_bindings"))
            results = []
            for i, batch in enumerate(samples):
                values = []
                for ident, plan in enumerate((base, graph)):
                    response = call(
                        sock,
                        dict(
                            id=f"compare-{i}-{ident}",
                            plan=plan,
                            task="embedding",
                            input=dict(texts=batch, return_usage=True),
                        ),
                    )
                    assert "ok" in response, response
                    values.append(response["ok"])
                expected, actual = values
                assert expected["usage"] == actual["usage"]
                delta = max(
                    abs(x - y)
                    for lhs, rhs in zip(
                        expected["vectors"], actual["vectors"], strict=True
                    )
                    for x, y in zip(lhs, rhs, strict=True)
                )
                assert delta <= 1e-5, delta
                results.append(
                    dict(
                        texts=len(batch),
                        tokens=actual["usage"]["input_tokens"],
                        max_abs_error=delta,
                    )
                )
            state = call(sock, {"instances": True})["instances"]
            bindings = state[graph]["load_report"]["stage_bindings"]
            assert bindings == plans[graph]["stage_bindings"]
    return dict(legacy=base, staged=graph, bindings=bindings, comparisons=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("legacy", "staged", "worker", "binary", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = check(args.legacy, args.staged, args.worker, args.binary)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
