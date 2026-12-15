"""Build a private worker with independently reversible O and down projections."""
from argparse import ArgumentParser
from pathlib import Path
import shutil

from readout_margin import build
from rms_trees import replace


def instrument(folder, source):
    plugin = folder/"extensions/dense-cuda"
    shutil.copy(Path(__file__).with_suffix(".cuh"), plugin)
    header = plugin/"full_window.cuh"
    src = replace(header.read_text(), "class Plan {", '#include "pack_order.cuh"\nclass Plan {')
    src = replace(src, "const Layer& b, bool first", "const Layer& b, unsigned layer, bool first")
    for site, key, width, line in (
            (0, "o", "qd", "project(b.o,reinterpret_cast<B*>(attention),h,qd,probe);"),
            (1, "down", "inner", "fp4.product<true>(b.down.fp4,out,out,h,inner,n,reinterpret_cast<unsigned char*>(scratch));")):
        src = replace(src, line, line+f"""
            if (span && fused)
                order::observe<{site},{width}>(fp4,b.{key}.fp4,scratch,out,compact ? q : x,n,layer);""")
    header.write_text(src)
    decoder = plugin/"decoder.cuh"
    decoder.write_text(replace(decoder.read_text(), "full.run(b,", "full.run(b,&b-layers.data(),"))
    source = replace(source, "return muxrt::serve_model(", "window::order::start();\n    int status=muxrt::serve_model(")
    return replace(source, "}, &pool);", "}, &pool);\n    window::order::finish();\n    return status;")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, name="worker.cu", transform=lambda src: instrument(args.folder, src))
