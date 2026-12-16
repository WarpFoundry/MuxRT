"""Build a private full-window worker storing 16 adjacent tokens of each KV head."""
from argparse import ArgumentParser
from pathlib import Path

from readout_margin import ROOT, build
from rms_trees import replace


def instrument(folder, source):
    local = folder/"extensions/dense-cuda"
    sdk = ROOT/"src/plugins/devices/cuda/native/include/muxrt"
    header = local/"full_window.cuh"
    text = header.read_text()
    for name in ("bf16_split.cuh", "bf16_span.cuh"):
        text = replace(text, f"<muxrt/{name}>", f'"{name}"')
        code = replace((sdk/name).read_text(), '"bf16_prefill.cuh"', '<muxrt/bf16_prefill.cuh>')
        if name == "bf16_split.cuh":
            # Update both reads of old pages and the append of the current row.
            before = "((page*16+t%16)*gridDim.y+blockIdx.y)*D"
            if code.count(before) != 2:
                raise ValueError("unexpected split attention page accesses")
            code = code.replace(before, "((size_t(page)*gridDim.y+blockIdx.y)*16+t%16)*D")
        else:
            code = replace(code, "((size_t(pages[p])*16+within)*heads+kh)*D",
                           "((size_t(pages[p])*heads+kh)*16+within)*D")
            code = replace(code, "pool+offset+t*heads*D", "pool+offset+t*D")
        (local/name).write_text(code)
    header.write_text(text)
    path = local/"window_rotary.cuh"
    path.write_text(replace(path.read_text(),
                            "((size_t(pages[p.table+p.index/16])*16+p.index%16)*8+head-Heads)*64",
                            "((size_t(pages[p.table+p.index/16])*8+head-Heads)*16+p.index%16)*64"))
    return source


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, name="worker.cu", transform=lambda s: instrument(args.folder, s))
