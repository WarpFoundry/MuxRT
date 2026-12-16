"""Check stream-ordered CUDA scratch allocation under fixed pool pressure."""
import os
from pathlib import Path
import subprocess
import tempfile

from tests.harness.service import ROOT
from tests.plugins.native_paged_attention import nvcc
from tests.plugins.native_step_program import cuda_domain


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "workspace"
        subprocess.run([*nvcc(), "--default-stream", "per-thread",
                        "-I", ROOT / "src/platform/native/include",
                        "-I", os.environ.get("MUXRT_JSON_INCLUDE", "/usr/include"),
                        ROOT / "src/plugins/devices/cuda/native/tests/workspace.cu",
                        "-ldl", "-o", exe], check=True)
        subprocess.run([exe, cuda_domain()], check=True)
