"""Test the native generation plugin against a deterministic model with no accelerator."""
from pathlib import Path
import subprocess
import tempfile

from tests.harness.service import ROOT


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "generation"
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-I", ROOT / "src/platform/native/include",
                        "-I", ROOT / "src/plugins/llm/execution/native/include",
                        ROOT / "tests/fixtures/native_pages/generation.cpp", "-o", exe], check=True)
        subprocess.run([exe], check=True)
