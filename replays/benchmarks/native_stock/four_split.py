"""Build a diagnostic NVFP4 worker with explicit FP32 down projection partials."""
from argparse import ArgumentParser
from pathlib import Path
import shutil
import json
import os

from readout_margin import build, ROOT
from prefill_slice import run
from rms_trees import replace


def instrument(folder, source):
    plugin = folder/"extensions/dense-cuda"
    sdk = ROOT/"src/plugins/devices/cuda/native/include/muxrt"
    # Use local headers so stock and diagnostic GEMM plans have distinct keys.
    fp = (sdk/"nvfp4.cuh").read_text()
    fp = replace(fp, '"cublas_loader.hpp"', '<muxrt/cublas_loader.hpp>')
    fp = replace(fp, 'void packed_product(const Weight& w,__nv_bfloat16* out',
                 'template<class Output> void packed_product(const Weight& w,Output* out')
    fp = replace(fp, 'std::tuple<unsigned,unsigned,unsigned>', 'std::tuple<unsigned,unsigned,unsigned,bool>')
    fp = replace(fp, 'std::make_tuple(m,n,k)', 'std::make_tuple(m,n,k,std::is_same_v<Output,float>)')
    fp = replace(fp, '&p.c,CUDA_R_16BF,n,m,n', '&p.c,std::is_same_v<Output,float> ? CUDA_R_32F : CUDA_R_16BF,n,m,n')
    (plugin/"nvfp4.cuh").write_text(fp)
    shutil.copy(sdk/"nvfp4_decode.cuh", plugin)
    cp = plugin/"checkpoint.hpp"
    cp.write_text(cp.read_text().replace('<muxrt/nvfp4.cuh>', '"nvfp4.cuh"')
                  .replace('<muxrt/nvfp4_decode.cuh>', '"nvfp4_decode.cuh"'))
    shutil.copy(Path(__file__).with_suffix(".cuh"), plugin)
    header = plugin/"full_window.cuh"
    src = replace(header.read_text(), "class Plan {", '#include "four_split.cuh"\nclass Plan {')
    line = "fp4.product<true>(b.down.fp4,out,out,h,inner,n,reinterpret_cast<unsigned char*>(scratch));"
    header.write_text(replace(src, line, line+"""
            if (span) segment::project(fp4,b.down.fp4,reinterpret_cast<unsigned char*>(scratch),out,n);"""))
    source = replace(source, "return muxrt::serve_model(", "window::segment::start();\n    int status=muxrt::serve_model(")
    return replace(source, "}, &pool);", "}, &pool);\n    cudaFree(window::segment::buffer);\n    return status;")


PANELS = {408024: (1, 2, 4), 2082451485: (1, 4), 20261216: (1, 4), 190731: (1, 4)}


def replay(model, folder, release):
    for seed, variants in PANELS.items():
        if seed != 408024:
            result = run(model, release, staggered=True, quality=True,
                         quality_seed=seed, four=True, slice_ms=0)
            (folder/f"{seed}-release.json").write_text(json.dumps(result)+"\n")
        for parts in variants:
            os.environ["MUXRT_SPLIT_DOWN"] = str(parts)
            result = run(model, folder/"bin/muxrt", staggered=True, quality=True,
                         quality_seed=seed, four=True, slice_ms=0)
            path = folder/f"{seed}-{parts}.json"
            path.write_text(json.dumps(dict(result, parts=parts))+"\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", type=Path, help="replay the four panels after building")
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, name="worker.cu", transform=lambda s: instrument(args.folder, s))
    descriptor = args.folder/"plugins/qk-norm/plugin.json"
    descriptor.write_text(descriptor.read_text().replace("{\n", '{\n  "max_sessions": 4,\n', 1))
    if args.model:
        replay(args.model, args.folder, args.binary)
