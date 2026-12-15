"""Compare production E2M1 rounding and a single division on the same BF16 lanes."""
from argparse import ArgumentParser
from pathlib import Path
import shutil

from readout_margin import ROOT, build
from rms_trees import replace

PAIR = "        auto pair=make_float2(values[2*j]*factor,values[2*j+1]*factor);"
COMPARE = """
        auto direct=[&](float v) { return scale.__x ? __fdiv_rn(v*global,float(scale)) : v*0.f; };
        auto ref=make_float2(direct(values[2*j]),direct(values[2*j+1]));
        auto diff=__nv_cvt_float2_to_fp4x2(pair,__NV_E2M1,cudaRoundNearest)
                 ^__nv_cvt_float2_to_fp4x2(ref,__NV_E2M1,cudaRoundNearest);
        if(diff) atomicAdd(changed+(global==64.f ? 0 : global==224.f ? 1 : 2),
                           unsigned(bool(diff&15))+unsigned(bool(diff&240)));
        pair=ref;"""
REPORT = """
    unsigned counts[3];
    check(cudaMemcpyFromSymbol(counts,muxrt::cuda::nvfp4::changed,sizeof(counts)));
    std::ofstream report(std::getenv("MUXRT_PACK_COUNTS"),std::ios::app);
    report<<Json(counts)<<'\\n';
    report.close();
    require(bool(report),"pack report failed");
    return status;
"""


def intervention(site):
    if site == "both":
        return COMPARE
    # Only these projections carry these global scales in this checkpoint.
    scale = {"gate": 224, "down": 64}[site]
    return replace(COMPARE, "pair=ref;", f"if(global=={scale}.f) pair=ref;")


def instrument(folder, source, site="both"):
    plugin = folder/"extensions/dense-cuda"
    inc = "src/plugins/devices/cuda/native/include"
    shutil.copytree(ROOT/inc, plugin/"include")
    header = plugin/"include/muxrt/nvfp4.cuh"
    text = replace(header.read_text(), "// The producer", "__device__ unsigned changed[3];\n// The producer")
    header.write_text(replace(text, PAIR, PAIR+intervention(site)))
    script = plugin/"build.sh"
    script.write_text(replace(script.read_text(), "-I"+inc, "-Iextensions/dense-cuda/include"))
    source = replace(source, "return muxrt::serve_model(", "int status=muxrt::serve_model(")
    return replace(source, "}, &pool);", "}, &pool);"+REPORT)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--site", choices=("both", "gate", "down"), default="both")
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, name="worker.cu", transform=lambda src: instrument(args.folder, src, args.site))
