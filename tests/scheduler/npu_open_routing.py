"""Route a packed denoising request after the fixed-width NPU plan decodes its input."""

import argparse
import ast
import json
import os
import shutil
import struct
import tempfile
from pathlib import Path

from tests.scheduler.device_headroom import catalog
from tests.runtime.package_checkpoints import serve
from tests.integration.packaged_models import reference
from tests.integration.service import ROOT, call


def replay(package, python):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model = root / "packed"
        shutil.copytree(package, model)
        spec = next(
            ast.literal_eval(n.value)
            for n in ast.parse((model / "muxrt_model.py").read_text()).body
            if isinstance(n, ast.Assign) and n.targets[0].id == "MUXRT_MODEL"
        )
        additions = ["muxrt_model.py", "packed.py"]
        shutil.copyfile(
            ROOT / "tests/fixtures/npu_denoiser/packed.py", model / "packed.py"
        )
        spec.update(
            entrypoint="packed:load",
            tasks=["sample-packed"],
            files=spec["files"] + additions,
        )
        for target in spec["targets"].values():
            target["files"] += additions
            target.pop("step_batch", None)
            target.pop("batch_work_mib", None)
        (model / "muxrt_model.json").write_text(json.dumps(spec))
        config = catalog(model, "--python", python)
        plans = {p["compute"][0].split(":")[0]: p for p in config["plans"]}
        gpu, npu = plans["cuda"], plans["npu"]
        assert gpu["options"]["revision"] == npu["options"]["revision"]
        busy = (
            Path("/sys/bus/pci/devices")
            / npu["compute"][0].split(":", 1)[1]
            / "npu_busy_time_us"
        )
        noise = [(0.5, -0.25), (-0.25, 0.5)]
        weights = [
            [v / 8 for v in row] for row in [(2, -1, 1, 0, 3, -3), (-2, 3, 0, 1, 1, 2)]
        ]
        expected = [reference(weights, xy) for xy in noise]

        def job(name, coords, **opts):
            packed = b"".join(struct.pack("<ff", *xy) for xy in coords)
            return dict(
                id=name,
                model=spec["model"],
                revision=npu["options"]["revision"],
                task="sample-packed",
                input=packed.hex(),
                trace=True,
                **opts,
            )

        with serve(
            root, config, dict(os.environ, MUXRT_CACHE=str(root / "cache"))
        ) as sock:
            before = int(busy.read_text())
            small = call(sock, job("one", noise[:1], plan=npu["id"]))
            npu_busy = int(busy.read_text()) - before
            assert "ok" in small, small
            npu_error = max(
                abs(a - b) for a, b in zip(small["ok"][0], expected[0], strict=True)
            )
            assert npu_error < 0.002 and npu_busy > 0
            before = int(busy.read_text())
            two = call(sock, job("two", noise))
            idle_delta = int(busy.read_text()) - before
            assert two["plan"] == gpu["id"] and idle_delta == 0, two
            steps = [(r["phase"], r["plan"]) for r in two["trace"]]
            assert (
                steps == [("open_declined", npu["id"])] + [("denoise", gpu["id"])] * 3
            )
            control = call(sock, job("control", noise, plan=gpu["id"]))
            assert two["ok"] == control["ok"]
            error = max(
                abs(a - b)
                for row, ref in zip(two["ok"], expected, strict=True)
                for a, b in zip(row, ref, strict=True)
            )
            assert error < 1e-6
            refused = call(sock, job("pinned", noise, devices=npu["compute"]))
            assert refused["error_kind"] == "plan_input_mismatch"
        return {
            "revision": npu["options"]["revision"],
            "one_npu_busy_us": npu_busy,
            "one_npu_error": npu_error,
            "two_npu_busy_us": idle_delta,
            "steps": steps,
            "fixed_npu_error": refused["error"],
            "two_gpu": two["ok"],
            "reference": expected,
            "max_abs_error": error,
            "matches_fixed_gpu": True,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("package", "python", "output"):
        parser.add_argument(field, type=Path)
    opts = parser.parse_args()
    opts.output.write_text(
        json.dumps(replay(opts.package.resolve(), opts.python.resolve()), indent=2)
        + "\n"
    )
