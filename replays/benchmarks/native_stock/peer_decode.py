"""Separate BF16 split count and projection order in a private decoder."""
from argparse import ArgumentParser
from pathlib import Path
from readout_margin import build
from rms_trees import replace


def variant(src, route):
    # Isolate the historical probes when building against the newer dual plan.
    if "const bool dual=dual_decode" in src:
        src = replace(src, "const bool dual=dual_decode && (wide_decode || (boundary==1 && total==2));", "const bool dual=false;")
    src = replace(src, "split(reinterpret_cast<B*>(attention));",
                  """split(reinterpret_cast<B*>(attention),muxrt::cuda::bf16_detail::ScalarStore{},
                      muxrt::cuda::DecodeSplit::fixed_eight);""")
    if route == "split":
        return src
    src = replace(src, "            if (!compact && n==1 && columns==h)", """            if (boundary && n==2 && !compact) {
                for (unsigned j=0;j<2;++j) {
                    auto xj=input+j*columns;
                    auto yj=out+j*rows;
                    if (columns==h)
                        muxrt::cuda::bf16_vector_product<h><<<rows/2,32>>>(weight.bf16,xj,yj);
                    else if (columns==qd)
                        muxrt::cuda::bf16_vector_product<qd><<<rows/2,32>>>(weight.bf16,xj,yj);
                    else gemm.product(weight.bf16,xj,yj,rows,columns,1);
                }
                return;
            }
            if (!compact && n==1 && columns==h)""")
    src = replace(src, "if (decode && !wide_decode && b.pair_gate) {", """if (decode && n==2 && b.pair_gate) {
                for(unsigned j=0;j<2;++j)
                    muxrt::cuda::bf16_pair::vector_product<h,2*inner><<<2*inner/64,128>>>(
                        b.pair_gate,b.gate.bf16,norm+j*h,out+j*2*inner);
            } else if (decode && !wide_decode && b.pair_gate) {""")
    if route == "shared":
        code = Path(__file__).with_name("peer_vector.cuh").read_text()
        src = replace(src, "class Plan {", code+"class Plan {")
        src = replace(src, "                for (unsigned j=0;j<2;++j) {", """                if (columns==h) {
                    peer_vector<h><<<rows/2,32>>>(weight.bf16,input,out,rows);
                    return;
                }
                if (columns==qd) {
                    peer_vector<qd><<<rows/2,32>>>(weight.bf16,input,out,rows);
                    return;
                }
                for (unsigned j=0;j<2;++j) {""")
        src = replace(src, """                for(unsigned j=0;j<2;++j)
                    muxrt::cuda::bf16_pair::vector_product<h,2*inner><<<2*inner/64,128>>>(
                        b.pair_gate,b.gate.bf16,norm+j*h,out+j*2*inner);""",
                      "                peer_vector<h><<<inner,32>>>(b.gate.bf16,norm,out,2*inner);")
    return src


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("route", choices=("split", "rows", "shared"))
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, name="full_window.cuh", transform=lambda src: variant(src, args.route))
