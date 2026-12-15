"""Allow cuBLASLt FP32 reductions for NVFP4 span down projections in a private build."""
from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess

from rms_oracle import ROOT
from rms_trees import replace


def build(binary, folder):
    include = Path("src/plugins/devices/cuda/native/include")
    shutil.copytree(ROOT/include, folder/include)
    shutil.copytree(ROOT/"extensions/dense-cuda", folder/"extensions/dense-cuda")
    for path in ("src/platform", "src/plugins/llm"):
        (folder/path).symlink_to(ROOT/path, target_is_directory=True)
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
    args = parser.parse_args()
    build(args.binary, args.output.resolve())
