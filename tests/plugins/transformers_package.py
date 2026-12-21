"""Package a Hugging Face checkpoint for the reference Transformers decoder without loading it.

Covers `prepare_model.py`: the architecture whitelist is read from the plugin worker, the
checkpoint is linked into a package whose manifest the catalog accepts, and the resident
budget is derived from the weight size plus the CUDA runtime charge.
"""

from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile

from tests.harness.service import ROOT

TOOLS = ROOT / "src/products/muxrt/tools"
WEIGHTS = 3 * 1024 * 1024
SKIP = 77
NO_GPU = "--gpu-only requires a ready GPU compute queue"


def checkpoint(root, architecture):
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"architectures": [architecture]}))
    (root / "tokenizer.json").write_text("{}")
    (root / "model.safetensors").write_bytes(b"\0" * WEIGHTS)
    (root / "README.md").write_text("not shipped")
    return root


def prepare(*args):
    return subprocess.run([sys.executable, str(ROOT / "tests/fixtures/transformers/prepare_model.py"), *map(str, args)],
                          capture_output=True, text=True, cwd=ROOT)


def trial():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        source = checkpoint(tmp / "tiny-llama", "LlamaForCausalLM")
        package = tmp / "pkg"
        done = prepare(source, package, "--context", "512", "--chunk", "64")
        assert done.returncode == 0, done.stderr
        spec = json.loads((package / "muxrt_model.json").read_text())
        assert spec["abi"] == 1 and spec["model"] == "tiny-llama" and spec["entrypoint"] == "model:build"
        assert spec["tasks"] == ["chat"], spec
        target = spec["targets"]["cuda"]
        assert (target["context"], target["chunk"], target["max_sessions"]) == (512, 64, 1), target
        # 3 MiB of weights with a 10% margin, plus the CUDA context and outside-pool headroom.
        assert target["resident_mib"] == {"$device": 4 + 512, "cpu:0": 4}, target
        shipped = sorted(p.relative_to(package).as_posix() for p in package.rglob("*") if p.is_file())
        assert shipped == ["checkpoint/config.json", "checkpoint/model.safetensors",
                           "checkpoint/tokenizer.json", "model.py", "muxrt_model.json"], shipped
        assert sorted(spec["files"]) == [s for s in shipped if s != "muxrt_model.json"], spec["files"]
        assert os.stat(package / "checkpoint/model.safetensors").st_ino == os.stat(source / "model.safetensors").st_ino

        fixed = prepare(source, tmp / "fixed", "--model", "named", "--resident-mib", "900")
        assert fixed.returncode == 0, fixed.stderr
        target = json.loads((tmp / "fixed/muxrt_model.json").read_text())["targets"]["cuda"]
        assert target["resident_mib"] == {"$device": 900, "cpu:0": 900}, target

        refused = prepare(checkpoint(tmp / "gpt2", "GPT2LMHeadModel"), tmp / "gpt2-pkg")
        assert refused.returncode != 0 and "GPT2LMHeadModel" in refused.stderr, refused.stderr
        assert "LlamaForCausalLM" in refused.stderr, refused.stderr
        assert not (tmp / "gpt2-pkg").exists()

        assert prepare(source, package).returncode != 0, "an existing output must not be replaced"

        # The package targets CUDA only, so catalog acceptance needs a ready GPU queue; on a
        # machine without one the checks above still ran and the module reports a skip.
        catalog = subprocess.run([sys.executable, str(TOOLS / "catalog.py"), str(package), "--gpu-only"],
                                 capture_output=True, text=True, cwd=ROOT)
        if catalog.returncode != 0 and NO_GPU in catalog.stderr:
            print(f"catalog acceptance needs a ready GPU compute queue ({NO_GPU})")
            sys.exit(SKIP)
        assert catalog.returncode == 0, catalog.stderr
        assert "tiny-llama" in catalog.stdout, catalog.stdout


if __name__ == "__main__":
    trial()
    print("transformers package: ok")
