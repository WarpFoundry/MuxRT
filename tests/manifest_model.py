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


def trial(python):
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
        entry.write_text("from ..sampler import load_model as build\n")
        shutil.copyfile(example / "weights.bin", model / "weights.bin")
        files = ["network/api/__init__.py", "network/sampler.py", "weights.bin"]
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
        entry.write_text("from ..sampler import load_model as build\n")
        spec["targets"]["cuda"]["files"] = ["weights.bin"]
        manifest.write_text(json.dumps(spec))
        invalid = subprocess.run(command, text=True, capture_output=True)
        assert invalid.returncode and "missing from target files" in invalid.stderr
        del spec["targets"]["cuda"]["files"]
        manifest.write_text(json.dumps(spec))

        job = {
            "id": "sample",
            "task": "sample-latent",
            "input": {"noise": [0.5, -0.25]},
            "trace": True,
        }
        env = dict(os.environ, EDGE_CACHE=str(root / "cache"))
        with serve(root, catalog, env) as sock:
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
        expected = reference(rows, job["input"]["noise"])
        error = max(
            abs(a - b) for a, b in zip(result["ok"]["latent"], expected, strict=True)
        )
        assert error < 1e-6 and result["ok"] == sdk["ok"]
        assert len(result["trace"]) == 3 and result["ok"]["device"].startswith("cuda")
        return dict(
            compute=plan["compute"],
            revision=plan["options"]["revision"],
            entrypoint=spec["entrypoint"],
            service=result["ok"],
            sdk=sdk["ok"],
            steps=len(result["trace"]),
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
    args.output.write_text(
        json.dumps(trial(str(args.python.resolve())), indent=2) + "\n"
    )
