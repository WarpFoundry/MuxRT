"""Build a private one-GEMM worker for early NVFP4 down projection order."""
from argparse import ArgumentParser
from pathlib import Path
import shutil

from readout_margin import build
from rms_trees import replace


def instrument(folder, source):
    plugin = folder/"extensions/dense-cuda"
    shutil.copy(Path(__file__).with_suffix(".cuh"), plugin)
    decoder = plugin/"decoder.cuh"
    text = replace(decoder.read_text(), "full.run(b,", "full.run(b,&b-layers.data(),")
    text = replace(text, "        uploads.finish();", """        uploads.finish();
        if (s.fp4) {
            namespace e=window::early;
            require(s.full_window() && layers.size()==36 && s.inner==e::k && s.hidden==e::h,
                    "unexpected down projection shape");
            for (unsigned i=0;i<e::depth;++i)
                e::arrange<<<e::h*e::groups/512,256>>>(layers[i].down.fp4);
            check(cudaGetLastError());
        }""")
    decoder.write_text(text)
    source = replace(source, "class Plan {", '#include "early_down.cuh"\nclass Plan {')
    source = replace(source, "const Layer& b, bool first", "const Layer& b, unsigned layer, bool first")
    return replace(source, "fp4.product<true>(b.down.fp4,",
                   """if (layer<early::depth) early::project(fp4,b.down.fp4,out,n,scratch);
            else fp4.product<true>(b.down.fp4,""")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, name="full_window.cuh", transform=lambda src: instrument(args.folder, src))
