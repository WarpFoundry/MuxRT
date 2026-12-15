"""Build isolated CUDA reduction experiments for prefill budget checks."""
from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess

from rms_oracle import ROOT
from rms_trees import replace


def build(binary, folder, *, zero_workspace=False):
    include = Path("src/plugins/devices/cuda/native/include")
    shutil.copytree(ROOT/include, folder/include)
    shutil.copytree(ROOT/"extensions/dense-cuda", folder/"extensions/dense-cuda")
    for path in ("src/platform", "src/plugins/llm"):
        (folder/path).symlink_to(ROOT/path, target_is_directory=True)
    if zero_workspace:
        header = folder/include/"muxrt/bf16_gemm.cuh"
        src = replace(header.read_text(), "api().workspace(handle,workspace,workspace_bytes)",
                      "api().workspace(handle,workspace,0)")
    else:
        header = folder/include/"muxrt/nvfp4.cuh"
        src = replace(header.read_text(), "            int count=0;", """            uint32_t reduction=(k==9728 && n==2560 && m>2)
                ? CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE : CUBLASLT_REDUCTION_SCHEME_NONE;
            check(api().MatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                    &reduction,sizeof(reduction)));
            int count=0;""")
    header.write_text(src)
    (folder/"bin").mkdir()
    shutil.copy2(binary, folder/"bin/muxrt")
    try:
        subprocess.run(["sh", "extensions/dense-cuda/build.sh", "plugins"], cwd=folder, check=True)
    finally:
        for path in ("src/platform", "src/plugins/llm"):
            (folder/path).unlink()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--zero-workspace", action="store_true",
                        help="test BF16 cuBLAS workspace size instead of NVFP4 down reduction")
    args = parser.parse_args()
    build(args.binary, args.output.resolve(), zero_workspace=args.zero_workspace)
