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
        backend = ROOT / "src/plugins/devices/cuda/native"
        for test in ("bf16_row_layout", "view_budget"):
            subprocess.run(["c++", "-std=c++17", "-O2", "-I", backend / "include",
                            backend / f"tests/{test}.cpp", "-o", Path(tmp) / test], check=True)
            subprocess.run([Path(tmp) / test], check=True)
        graph = Path(tmp) / "graph_transfer"
        subprocess.run([*nvcc(), "--default-stream", "per-thread", "-Xlinker", "--wrap=cudaMallocHost",
                        backend / "tests/graph_transfer.cu", "-o", graph], check=True)
        subprocess.run([graph], check=True)
        upload = Path(tmp) / "weight_upload"
        subprocess.run([*nvcc(), "--default-stream", "per-thread", "-Xlinker", "--wrap=cudaMallocHost",
                        backend / "tests/weight_upload.cu", "-o", upload], check=True)
        subprocess.run([upload, tmp], check=True)
        checkpoints = Path(tmp) / "graph_checkpoints"
        subprocess.run([*nvcc(), "--default-stream", "per-thread",
                        backend / "tests/graph_checkpoints.cu", "-o", checkpoints], check=True)
        subprocess.run([checkpoints], check=True)
        subprocess.run([checkpoints, "auto"], check=True)
        for source in ("src/plugins/devices/cuda/native/tests/kernel_dispatch.cu",
                       "src/plugins/devices/cuda/native/tests/paged_turn.cu",
                       "src/plugins/devices/cuda/native/tests/terminal_rows.cu",
                       "tests/fixtures/native_pages/attention.cu",
                       "tests/fixtures/native_pages/bf16_prefill.cu",
                       "tests/fixtures/native_pages/bf16_prefix.cu",
                       "tests/fixtures/native_pages/bf16_pair.cu",
                       "extensions/dense-cuda/tests/projection.cu",
                       "extensions/dense-cuda/tests/window_rotary.cu",
                       "extensions/dense-cuda/tests/mha64.cu",
                       "extensions/dense-cuda/tests/readout.cu",
                       "extensions/dense-cuda/tests/prefill.cu"):
            exe = Path(tmp) / Path(source).stem
            subprocess.run([*nvcc(), ROOT / source, "-o", exe], check=True)
            subprocess.run([exe], check=True)
        activation = ROOT / "src/plugins/devices/cuda/native/tests/bf16_swiglu.cu"
        exe = Path(tmp) / activation.stem
        subprocess.run([*nvcc(), activation, "-o", exe], check=True)
        subprocess.run([exe], check=True)
        if include := os.environ.get("MUXRT_FLASHINFER_INCLUDE"):
            subprocess.run([*nvcc(), "-DMUXRT_FLASHINFER_ACTIVATION", "-I", include,
                            activation, "-o", exe], check=True)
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
                # Block-scaled MMA needs the family-specific PTX target.
                capability = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                    text=True).splitlines()
                probe = subprocess.run([nvcc()[0], "-arch=compute_120f", "-E", "-x", "cu",
                                        os.devnull], capture_output=True)
                if capability == ["12.0"] and probe.returncode == 0:
                    exe = Path(tmp) / "nvfp4_decode"
                    flags = [arg for arg in nvcc() if arg != "-arch=native"]
                    subprocess.run([*flags, "-gencode", "arch=compute_120f,code=compute_120f",
                                    "--default-stream", "per-thread", "-I", sdk,
                                    ROOT / "tests/fixtures/native_pages/nvfp4_decode.cu",
                                    "-ldl", "-o", exe], check=True)
                    subprocess.run([exe], check=True)
