"""Build a private worker with independently selectable BF16 GEMM reduction sites."""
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
    header = folder/include/"muxrt/bf16_gemm.cuh"
    src = replace(header.read_text(), "        ~Library()", """        decltype(&cublasSetMathMode) mode=find<decltype(mode)>("cublasSetMathMode");
        ~Library()""")
    src = replace(src, "    cublasHandle_t handle=nullptr;", """    cublasHandle_t handle=nullptr;
    unsigned mask=0;
    mutable bool full=false;""")
    src = replace(src, "        check(api().create(&handle));", """        auto option=std::getenv("MUXRT_BF16_REDUCTIONS");
        if (!option || !api().mode) throw std::runtime_error("missing reduction policy");
        mask=std::stoul(option);
        check(api().create(&handle));""")
    src = replace(src, "        const float one=1,zero=0;", """        const unsigned site=m==6144 ? 1 : k==4096 ? 2 : m==19456 ? 4 : 8;
        const bool selected=mask&site;
        if (selected!=full) {
            check(api().mode(handle,selected ? CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION : CUBLAS_DEFAULT_MATH));
            full=selected;
        }
        const float one=1,zero=0;""")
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
