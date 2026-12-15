"""Test single-row QKV and output reductions with mixed split attention."""
from argparse import ArgumentParser
from pathlib import Path

from peer_attention import attention
from readout_margin import build
from rms_trees import replace


def projection(src):
    src = attention(src)
    src = replace(src, '        if (mixed)\n            rotate_decode', '''        if (mixed && full_bf16)
            muxrt::cuda::bf16_vector_product<h><<<(qd+2*kd)/2,32>>>(
                b.q.bf16,norm+single*h,out+single*(qd+2*kd));
        if (mixed)
            rotate_decode''')
    return replace(src, '            project(b.o,reinterpret_cast<B*>(attention),h,qd,probe);', '''            project(b.o,reinterpret_cast<B*>(attention),h,qd,probe);
        if (mixed && full_bf16) {
            const unsigned row=compact ? unsigned(single!=0) : single;
            muxrt::cuda::bf16_vector_product<qd><<<h/2,32>>>(
                b.o.bf16,reinterpret_cast<B*>(attention)+row*qd,out+row*h);
        }''')


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, name="full_window.cuh", transform=projection)
