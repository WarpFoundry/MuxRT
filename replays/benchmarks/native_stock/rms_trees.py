"""Build private prefill RMSNorm variants without changing residual rounding."""
from argparse import ArgumentParser
from pathlib import Path

from rms_oracle import build


def replace(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old}")
    return src.replace(old, new)


def variant(src, post, following, contract, *, packed=False):
    add = "<true,true>" if packed else "<true>"
    resume = "<false,true>" if packed else ""
    # Both kernels implement the same weighted normalization but the
    # residual entering the post-attention add must be rounded first.
    start = src.index("// Reduce eight")
    if packed:
        start = src.index("template<bool Add", start)
    middle = src.index("// The embedding and post-attention")
    end = src.index("template<bool Round=false>")
    group, stripe = src[start:middle], src[middle:end]
    if post == 16:
        kernel = replace(group, "void grouped_rms(", "void grouped_post(")
        # The deployed Post specialization only accepts unpacked BF16.
        # The isolated NVFP4 probe also packs and can disable contraction.
        kernel = replace(kernel, "if constexpr(Post || Hidden==2048 || (Hidden==1024 && !AfterDown)) v[i]=bf(v[i]);", "v[i]=bf(v[i]);")
        kernel = replace(kernel, "if constexpr(Post) a[i]=", f"if constexpr({str(contract).lower()}) a[i]=")
        src = replace(src, f"post_rms{add}<<<n,256>>>", f"grouped_post{add}<<<n,512>>>")
        src = replace(src, "template<bool Round=false>", kernel+"template<bool Round=false>")
    if following == 8:
        kernel = replace(stripe, "void post_rms(", "void striped_following(")
        kernel = replace(kernel, "bf(vals[j][i])+float(inc[i])", "vals[j][i]+float(inc[i])")
        if contract:
            kernel = replace(kernel, "__fmaf_rn(first,first,__fmul_rn(second,second))",
                             "__fmaf_rn(second,second,__fmul_rn(first,first))")
        src = replace(src, f"grouped_rms{add}<<<n,512>>>", f"striped_following{add}<<<n,256>>>")
        src = replace(src, f"grouped_rms{resume}<<<n,512>>>", f"post_rms{resume}<<<n,256>>>")
        src = replace(src, "template<bool Round=false>", kernel+"template<bool Round=false>")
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
