"""Check interleaved CUDA paged attention and dense projection arithmetic."""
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
        for source in ("tests/fixtures/native_pages/attention.cu",
                       "tests/fixtures/native_pages/bf16_prefill.cu",
                       "tests/fixtures/native_pages/bf16_pair.cu",
                       "extensions/dense-cuda/tests/projection.cu",
                       "extensions/dense-cuda/tests/readout.cu",
                       "extensions/dense-cuda/tests/prefill.cu"):
            exe = Path(tmp) / Path(source).stem
            subprocess.run([*nvcc(), ROOT / source, "-o", exe], check=True)
            subprocess.run([exe], check=True)
        sdk = Path(os.environ.get("MUXRT_CUBLAS_ROOT",
                                  os.environ.get("CUDA_HOME", "/usr/local/cuda"))) / "include"
        if (sdk / "cuda_fp4.h").exists() and (sdk / "cublasLt.h").exists():
            exe = Path(tmp) / "nvfp4_pack"
            subprocess.run([*nvcc(), "-I", sdk, ROOT / "tests/fixtures/native_pages/nvfp4_pack.cu",
                            "-o", exe], check=True)
            subprocess.run([exe], check=True)
            # The fused path needs the same cuBLASLt and FP4 headers as the worker.
            if (sdk / "cublas_v2.h").exists():
                exe = Path(tmp) / "nvfp4_norm"
                subprocess.run([*nvcc(), "-I", sdk, "-DMUXRT_DENSE_CUBLAS",
                                "-I", ROOT / "src/platform/native/include",
                                "-I", ROOT / "src/plugins/llm/execution/native/include",
                                ROOT / "extensions/dense-cuda/tests/nvfp4_norm.cu",
                                "-ldl", "-o", exe], check=True)
                subprocess.run([exe], check=True)
