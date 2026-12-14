"""Exercise logical page ownership with no worker or accelerator dependencies."""
from pathlib import Path
import subprocess
import tempfile

from tests.harness.service import ROOT


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "pages"
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-I", ROOT / "src/platform/native/include",
                        ROOT / "tests/fixtures/native_pages/pages.cpp", "-o", exe], check=True)
        subprocess.run([exe], check=True)
