"""Build private prefill RMSNorm variants without changing residual rounding."""
from argparse import ArgumentParser
from pathlib import Path

from rms_oracle import build


def replace(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old}")
    return src.replace(old, new)


def variant(src, post, following, contract):
    # Both kernels implement the same weighted normalization but the
    # residual entering the post-attention add must be rounded first.
    start = src.index("// Reduce eight")
    middle = src.index("// The embedding and post-attention")
    end = src.index("__global__ void combine")
    group, stripe = src[start:middle], src[middle:end]
    if post == 16:
        kernel = replace(group, "void grouped_rms(", "void grouped_post(")
        kernel = replace(kernel, "v[i]+=float(residual[i])", "v[i]=bf(v[i])+float(residual[i])")
        if contract:
            # Compute each pair of squares with only one intermediate
            # rounding, preserving the subsequent 4 and 1 lane distances.
            kernel = replace(kernel, "for(int step : {2,4,1})", """for(int i=0;i<8;++i)
        if (!(i&2)) a[i]=__fmaf_rn(v[i],v[i],a[i+2]);
    #pragma unroll
    for(int step : {4,1})""")
        src = replace(src, "post_rms<true><<<n,256>>>", "grouped_post<true><<<n,512>>>")
        src = replace(src, "__global__ void combine", kernel+"__global__ void combine")
    if following == 8:
        kernel = replace(stripe, "void post_rms(", "void striped_following(")
        kernel = replace(kernel, "bf(vals[j][i])+float(inc[i])", "vals[j][i]+float(inc[i])")
        if contract:
            kernel = replace(kernel, "__fmaf_rn(first,first,__fmul_rn(second,second))",
                             "__fmaf_rn(second,second,__fmul_rn(first,first))")
        src = replace(src, "grouped_rms<true><<<n,512>>>", "striped_following<true><<<n,256>>>")
        src = replace(src, "grouped_rms<<<n,512>>>", "post_rms<<<n,256>>>")
        src = replace(src, "__global__ void combine", kernel+"__global__ void combine")
    return src


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    for site in ("post", "following"):
        parser.add_argument(site, type=int, choices=(8, 16))
    parser.add_argument("--contract", action="store_true", help="match the observed multiply-add order")
    args = parser.parse_args()
    args.output.mkdir()
    build(args.output.resolve(), args.binary, lambda s: variant(s, args.post, args.following, args.contract))
