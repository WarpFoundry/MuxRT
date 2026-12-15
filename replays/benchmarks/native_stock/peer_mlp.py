"""Restore the singleton's four solo projection reductions in mixed BF16 turns."""
from argparse import ArgumentParser
from pathlib import Path

from peer_projection import projection
from readout_margin import build
from rms_trees import replace


def mlp(src):
    src = projection(src)
    src = replace(src, "            auto middle=reinterpret_cast<B*>(stage);", """            const unsigned row=compact && single ? 1 : single;
            if (mixed && dual_decode)
                muxrt::cuda::bf16_pair::vector_product<h,2*inner><<<2*inner/64,128>>>(
                    b.pair_gate,b.gate.bf16,norm+row*h,out+row*2*inner);
            auto middle=reinterpret_cast<B*>(stage);""")
    return replace(src, "            project(b.down,middle,h,inner,probe);", """            project(b.down,middle,h,inner,probe);
            if (mixed && dual_decode)
                gemm.product(b.down.bf16,middle+row*inner,out+row*h,h,inner,1);""")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, name="full_window.cuh", transform=mlp)
