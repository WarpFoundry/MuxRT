"""Compare NVFP4 packing around all seven E2M1 decision boundaries."""
from argparse import ArgumentParser
import ctypes
import json
from pathlib import Path

import torch
import vllm
from safetensors import safe_open
from vllm._custom_ops import scaled_fp4_quant

from staggered_panel import identity


def inputs(global_scale):
    # Each 16-channel block has one positive finite BF16 peak, one
    # neighbour and the nearest BF16 value per midpoint, plus zero.
    # Include the all-zero block as well.
    bits = torch.arange(0x7f80, device="cuda", dtype=torch.int32)
    peak = bits.short().view(torch.bfloat16)
    local = ((peak.double()/6)*global_scale).clamp(max=448).float().to(torch.float8_e4m3fn)
    steps = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.], device="cuda")
    middle = local.float().double()[:, None]*steps/global_scale
    nearest = middle.bfloat16()
    raw = nearest.view(torch.int16).int()
    lo = raw-(nearest.double() >= middle).int()
    hi = raw+(nearest.double() <= middle).int()
    for label, other in (("below", lo), ("above", hi)):
        pairs = torch.stack((raw, other), dim=2).flatten(1).clamp(min=0)
        pairs = torch.minimum(pairs, bits[:, None])
        block = torch.cat((bits[:, None], pairs, torch.zeros_like(bits[:, None])), dim=1)
        x = block.short().view(torch.bfloat16).reshape(-1, 2560)
        yield label+"+", x
        yield label+"-", -x


def run(model, library):
    pack = ctypes.CDLL(str(library.resolve())).pack_rows
    pack.argtypes = [ctypes.c_void_p]*2+[ctypes.c_uint]*2+[ctypes.c_float, ctypes.c_uint, ctypes.c_int]
    checkpoint, = model.glob("*.safetensors")
    with safe_open(checkpoint, framework="pt", device="cpu") as weights:
        scales = {k: weights.get_tensor(k).item() for k in weights.keys() if k.endswith(".input_global_scale")}
    result = dict(identity(model), vllm=vllm.__version__, torch=str(torch.__version__),
                  scales=scales, trials=[])

    def compare(value, label, x, gated=False):
        if not x.is_contiguous() or x.dtype != torch.bfloat16:
            raise ValueError("expected contiguous BF16")
        m, k = x.shape
        if gated:
            k //= 2
        rows = torch.arange(m, device="cuda")[:, None]
        groups = torch.arange(k//16, device="cuda")[None, :]
        slots = ((rows//128)*(k//64)+groups//4)*512+(rows%32)*16+((rows//32)%4)*4+groups%4
        scale = torch.tensor(value, device="cuda")
        if gated:
            codes = torch.empty((m, k//2), dtype=torch.uint8, device="cuda")
            tiles = torch.empty(((m+127)//128*128, k//64), dtype=torch.int32, device="cuda")
            torch.ops._C.silu_and_mul_nvfp4_quant(codes, tiles, x, scale)
        else:
            codes, tiles = scaled_fp4_quant(x, scale)
        ref = tiles.view(torch.uint8).flatten()[slots]
        offset = m*k//2
        for width in (4, 8):
            raw = torch.empty(offset+tiles.numel()*tiles.element_size(), device="cuda", dtype=torch.uint8)
            # A skipped store must disagree, even for zero and saturated groups.
            raw[:offset].copy_(~codes.view(torch.uint8).flatten())
            raw[offset:][slots] = ~ref
            torch.cuda.synchronize()
            if pack(x.data_ptr(), raw.data_ptr(), m, k, value, width, gated):
                raise RuntimeError("pack failed")
            diff = (raw[:offset]^codes.flatten().view(torch.uint8)).reshape(-1, 8)
            bad = ((diff & 15) != 0).sum(1)+(diff >= 16).sum(1)
            wrong = (ref != raw[offset:][slots]).flatten()
            idx = ((bad > 0) | wrong).nonzero().flatten()
            result["trials"].append([value, width, label, bad.sum().item(),
                                     wrong.sum().item(), idx[:8].tolist()])

    for value in sorted(set(scales.values())):
        for label, x in inputs(value):
            compare(value, label, x)
    torch.manual_seed(130)
    gate = torch.randn((256, 2*9728), device="cuda", dtype=torch.bfloat16)
    for value in sorted({v for k, v in scales.items() if ".down_proj." in k}):
        compare(value, "silu", gate, True)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("model", "library", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = run(args.model, args.library)
    args.output.write_text(json.dumps(result)+"\n")
    from check_pack_midpoints import check
    check(result)
