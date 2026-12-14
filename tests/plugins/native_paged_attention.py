"""Compare interleaved CUDA paged attention to a dense double-precision reference."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from tests.harness.service import ROOT


def nvcc():
    home = os.environ.get("CUDA_HOME")
    compiler = Path(home) / "bin/nvcc" if home else shutil.which("nvcc")
    if not compiler or not Path(compiler).is_file() or not shutil.which("nvidia-smi"):
        print("needs CUDA compiler and NVIDIA driver")
        raise SystemExit(77)
    query = subprocess.run(["nvidia-smi", "-L"], capture_output=True)
    if query.returncode or b"GPU " not in query.stdout:
        print("needs a visible CUDA GPU")
        raise SystemExit(77)
    return [compiler, "-std=c++17", "-arch=native", "-O2",
            "-I", ROOT / "src/plugins/devices/cuda/native/include"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "attention"
        subprocess.run([*nvcc(), ROOT / "tests/fixtures/native_pages/attention.cu", "-o", exe], check=True)
        subprocess.run([exe], check=True)
