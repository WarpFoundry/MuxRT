"""Verify independent task admission and session lifetime without a GPU."""
from pathlib import Path
import subprocess
import tempfile

from tests.harness.service import ROOT


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/"serial_models"
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-I", ROOT/"src/platform/native/include",
                        ROOT/"tests/fixtures/execution_plan/serial_models.cpp", "-o", exe], check=True)
        subprocess.run([exe], check=True)
