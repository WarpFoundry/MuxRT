"""Use a 32-lane down projection and optionally reuse the cached BF16 gate tiles."""
from argparse import ArgumentParser
from pathlib import Path

from peer_decode import variant
from readout_margin import build
from rms_trees import replace


def fast(source, cached):
    src = variant(source, "shared")
    start = src.index("                for (unsigned j=0;j<2;++j) {")
    end = src.index("                return;", start)
    src = replace(src, src[start:end], """                peer_down<inner><<<rows,32>>>(weight.bf16,input,out,rows);
""")
    kernels = Path(__file__).with_name("peer_down.cuh").read_text()
    if cached:
        kernels += Path(__file__).with_name("peer_gate.cuh").read_text()
        src = replace(src, "peer_vector<h><<<inner,32>>>(b.gate.bf16,norm,out,2*inner);",
                      "peer_gate<h,2*inner><<<2*inner/64,128>>>(b.pair_gate,b.gate.bf16,norm,out);")
    return replace(src, "class Plan {", kernels+"class Plan {")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, name="full_window.cuh", transform=lambda src: fast(src, args.cached))
