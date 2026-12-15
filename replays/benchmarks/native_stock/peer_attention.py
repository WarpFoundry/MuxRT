"""Keep single-row split attention inside a shared prompt projection."""
from argparse import ArgumentParser
from pathlib import Path

from readout_margin import build
from rms_trees import replace


def attention(src):
    src = replace(src, '        if (span)\n            append_rotary', '''
        const bool mixed=span && boundary && (boundary==1 || boundary+1==total) && (next || need_logits);
        const unsigned single=boundary==1 ? 0 : total-1;
        const unsigned start=mixed && !single;
        if (mixed)
            rotate_decode<<<dim3(1,10),dim3(32,4)>>>(out+single*(qd+2*kd),q,k,v,b.q_norm,b.k_norm,
                positions+single,eps,rotary);
        if (span)
            append_rotary''')
    src = replace(src, 'dim3(n,10),dim3(32,4)>>>(out,span_queries,b.q_norm,b.k_norm,\n                positions,',
                  'dim3(n-mixed,10),dim3(32,4)>>>(out+start*(qd+2*kd),span_queries+start*qd,b.q_norm,b.k_norm,\n                positions+start,')
    src = replace(src, '                check(muxrt::cuda::bf16_span_prefill(positions+last',
                  '                if (mixed && last==single) continue;\n                check(muxrt::cuda::bf16_span_prefill(positions+last')
    src = replace(src, 'bf16_span_prefill(positions,pages,span_queries,',
                  'bf16_span_prefill(positions+start,pages,span_queries+start*qd,')
    return replace(src, 'reinterpret_cast<B*>(attention),n,32,8,nullptr,boundary));', '''reinterpret_cast<B*>(attention)+start*qd,n-mixed,32,8,nullptr,mixed ? 0 : boundary));
        }
        if (mixed) {
            const unsigned target=compact ? unsigned(single!=0) : single;
            check(muxrt::cuda::bf16_split_decode(positions+single,pages,q,k,v,static_cast<B*>(b.keys),
                  static_cast<B*>(b.values),reinterpret_cast<B*>(attention)+target*qd,8,Shape::context,
                  reinterpret_cast<float*>(scratch),muxrt::cuda::split_elements(8)));''')


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, name="full_window.cuh", transform=attention)
