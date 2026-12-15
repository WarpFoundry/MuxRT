"""Build isolated CUDA reduction experiments for prefill budget checks."""
from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess

from rms_oracle import ROOT
from rms_trees import replace


def build(binary, folder, *, zero_workspace=False, tile_rows=False, observe=False, isolate=False, recheck=False):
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
        if tile_rows:
            # Input and output alias. Pack every row first, then slice codes
            # and the trailing scale array on whole 128-row tile boundaries.
            src = replace(src, "        packed_product(w,out,n,k,m,scratch);", """        if constexpr(Gated) {
            if (m>2 && k==9728 && n==2560) {
                for (unsigned i=0;i<m;i+=128)
                    multiply(w,out+i*n,n,k,m-i>128 ? 128 : m-i,
                             scratch+i*k/2,xs+i*k/16,true);
                return;
            }
        }
        packed_product(w,out,n,k,m,scratch);""")
            src = replace(src, "        auto [it,created]=plans.try_emplace(std::make_tuple(m,n,k));",
                          """        multiply(w,out,n,k,m,scratch,xs,false);
    }
    void multiply(const Weight& w,__nv_bfloat16* out,unsigned n,unsigned k,unsigned m,
                  unsigned char* scratch,unsigned char* xs,bool tiled) {
        auto [it,created]=plans.try_emplace(std::make_tuple(m,n,k,tiled));""")
            src = replace(src, "std::tuple<unsigned,unsigned,unsigned>", "std::tuple<unsigned,unsigned,unsigned,bool>")
            src = replace(src, "reduction=(k==9728 && n==2560 && m>2)", "reduction=tiled")
    if recheck:
        from down_recheck import instrument
        instrument(folder)
    if observe or isolate:
        from down_flow import instrument
        instrument(folder, isolate)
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
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--tile-rows", action="store_true", help="bound NVFP4 down projections to one scale tile")
    variant.add_argument("--zero-workspace", action="store_true",
                        help="test BF16 cuBLAS workspace size instead of NVFP4 down reduction")
    probe = parser.add_mutually_exclusive_group()
    probe.add_argument("--recheck", action="store_true", help="trace sparse FP32 down corrections")
    probe.add_argument("--isolate", action="store_true", help="isolate the two paths out of one layer")
    probe.add_argument("--observe", action="store_true", help="trace tiled prefill layer by layer")
    args = parser.parse_args()
    if (args.observe or args.isolate or args.recheck) and not args.tile_rows:
        parser.error("probe requires --tile-rows")
    build(args.binary, args.output.resolve(), zero_workspace=args.zero_workspace, tile_rows=args.tile_rows,
          observe=args.observe, isolate=args.isolate, recheck=args.recheck)
