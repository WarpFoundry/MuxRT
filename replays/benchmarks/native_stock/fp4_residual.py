"""Isolated NVFP4 skip-path rounding experiments, leaving RMS inputs unchanged."""
from argparse import ArgumentParser
from pathlib import Path

from readout_margin import build
from rms_trees import replace


def modify(src, mode):
    if mode == "bf16":
        return replace(src, "            memcpy(&chunk,vals[j],16);", """
            // Store the BF16 skip, keeping the sum for the current RMS.
            float saved[4];
            #pragma unroll
            for(int i=0;i<4;++i) saved[i]=bf(vals[j][i]);
            memcpy(&chunk,saved,16);""")
    if mode == "fp32":
        return replace(src, "bf(vals[j][i])+float(inc[i])", "vals[j][i]+float(inc[i])")
    raise ValueError(mode)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("mode", choices=("bf16", "fp32"))
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, name="full_window.cuh", transform=lambda src: modify(src, args.mode))
