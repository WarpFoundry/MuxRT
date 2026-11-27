"""Deploy an unregistered multi-file denoiser using only a JSON manifest."""

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from package_checkpoints import serve
from packaged_models import reference
from service import ROOT, call


# This deployment exports one ordinary callable. Its internal iterations never
# cross the worker protocol and require no phase or batching declarations.
WHOLE_CALL = """from ... import load_model

def build(context):
    sampler = load_model(context)
    def predict(task, data):
        state = sampler.open(task, {"noise": data})
        try:
            while True:
                progress = sampler.step(state)
                if "output" in progress:
                    return progress["output"]["latent"]
        finally:
            state.close()
    return predict
"""


def trial(python, whole_call=False):
    example = ROOT / "examples/latent_denoiser"
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        model = root / "model"
        source = model / "network"
        source.mkdir(parents=True)
        # Existing model code stays independent of the deployment declaration.
        original = (example / "edge_model.py").read_text()
        declaration = next(
            node
            for node in ast.parse(original).body
            if isinstance(node, ast.Assign) and node.targets[0].id == "EDGE_MODEL"
        )
        spec = ast.literal_eval(declaration.value)
        lines = original.splitlines(keepends=True)
        del lines[declaration.lineno - 1 : declaration.end_lineno]
        (source / "sampler.py").write_text("".join(lines))
        (source / "api").mkdir()
        entry = source / "api/__init__.py"
        api = WHOLE_CALL if whole_call else "from ..sampler import load_model as build\n"
        entry.write_text(api)
        shutil.copyfile(example / "weights.bin", model / "weights.bin")
        files = ["network/api/__init__.py", "network/sampler.py", "weights.bin"]
        if whole_call:
            # This model exposes its constructor through its package initializer.
            (model / "__init__.py").write_text("from .network.sampler import load_model\n")
            files.append("__init__.py")
            del spec["model"]
            spec["tasks"] = ["apply"]
            spec["targets"]["cuda"]["input_max_items"] = {"apply": {"": 2}}
            for key in ("phase_work_mib", "step_batch", "batch_work_mib"):
                del spec["targets"]["cuda"][key]
        spec.update(entrypoint="network.api:build", files=files)
        # Keep the legacy declaration unselected when both are present.
        (model / "edge_model.py").write_text(
            "raise AssertionError('legacy entry selected')"
        )
        manifest = model / "edge_model.json"
        manifest.write_text(json.dumps(spec))
        command = [
            sys.executable,
            ROOT / "tools/catalog.py",
            model,
            "--gpu-only",
            "--python",
            python,
        ]
        catalog = json.loads(subprocess.check_output(command))
        (plan,) = catalog["plans"]
        assert set(plan["release"]) == {"edge_model.json", *files}

        entry.write_text(entry.read_text() + "# another revision\n")
        changed = json.loads(subprocess.check_output(command))["plans"][0]
        assert changed["id"] != plan["id"]
        entry.write_text(api)
        spec["targets"]["cuda"]["files"] = ["weights.bin"]
        manifest.write_text(json.dumps(spec))
        invalid = subprocess.run(command, text=True, capture_output=True)
        assert invalid.returncode and "missing from target files" in invalid.stderr
        del spec["targets"]["cuda"]["files"]
        manifest.write_text(json.dumps(spec))

        noise = [0.5, -0.25]
        job = {
            "id": "sample",
            "task": "apply" if whole_call else "sample-latent",
            "input": noise if whole_call else {"noise": noise},
            "trace": True,
        }
        env = dict(os.environ, EDGE_CACHE=str(root / "cache"))
        with serve(root, catalog, env) as sock:
            if whole_call:
                rejected = call(sock, dict(job, id="too-wide", input=noise + [0.0]))
                assert "at most 2 items" in rejected["error"], rejected
                instances = call(sock, {"instances": True})["instances"]
                assert instances[plan["id"]]["state"] == "unloaded"
            result = call(sock, job)
            assert "ok" in result, result
        shutil.rmtree(model)
        sdk = json.loads(
            subprocess.check_output(
                [
                    ROOT / "target/release/examples/stream_input",
                    root / "catalog.json",
                    plan["id"],
                ],
                input=json.dumps(job) + "\n",
                text=True,
                env=env,
                timeout=120,
            )
        )
        rows = [
            [v / 8 for v in row] for row in [(2, -1, 1, 0, 3, -3), (-2, 3, 0, 1, 1, 2)]
        ]
        expected = reference(rows, noise)
        latent = result["ok"] if whole_call else result["ok"]["latent"]
        error = max(
            abs(a - b) for a, b in zip(latent, expected, strict=True)
        )
        assert error < 1e-6 and result["ok"] == sdk["ok"]
        work = [row["work"] for row in result["trace"]]
        unit, turns = ("calls", 1) if whole_call else ("noise_steps", 3)
        assert work == [{"unit": unit, "count": 1}] * turns
        if not whole_call:
            assert result["ok"]["device"].startswith("cuda")
        return dict(
            compute=plan["compute"],
            revision=plan["options"]["revision"],
            entrypoint=spec["entrypoint"],
            package_root_init="__init__.py" in files,
            model_name_declared="model" in spec,
            service=result["ok"],
            sdk=sdk["ok"],
            **({"oversized_array_rejected_while_cold": True} if whole_call else {}),
            steps=len(result["trace"]),
            work_unit=unit,
            reference=expected,
            max_abs_error=error,
            sdk_from_installed_release=True,
            missing_target_entry_rejected=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    python = str(args.python.resolve())
    result = trial(python)
    result["opaque_forward"] = trial(python, whole_call=True)
    assert result["service"]["latent"] == result["opaque_forward"]["service"]
    args.output.write_text(json.dumps(result, indent=2) + "\n")
