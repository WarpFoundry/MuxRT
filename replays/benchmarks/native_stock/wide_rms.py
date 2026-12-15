"""Private FP64 sum-of-squares reference for the two fused RMS kernels."""
from argparse import ArgumentParser
from pathlib import Path

from readout_margin import build
from rms_trees import replace


def wide(source):
    for kernel, count, value in (("grouped_rms", 8, "v[i]"), ("post_rms", 12, "vals[i/4][i%4]")):
        start = source.index("    float a[", source.index("void "+kernel+"("))
        end = source.index("    float scale=rsqrtf", start)
        part = source[start:end]
        shuffle = part[part.index("    #pragma unroll", part.index("float total=")):]
        body = f"""    double total=0;
    #pragma unroll
    for(int i=0;i<{count};++i) total+=double({value})*double({value});
"""
        source = replace(source, part, body+replace(shuffle, "__shared__ float sums", "__shared__ double sums"))
    return source


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, name="full_window.cuh", transform=wide)
