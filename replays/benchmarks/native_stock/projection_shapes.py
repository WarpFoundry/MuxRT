"""Compare native and FlashInfer NVFP4 projections with identical BF16 inputs."""
from argparse import ArgumentParser
import ctypes
import json
from pathlib import Path

import torch
import vllm
from safetensors import safe_open
from vllm._custom_ops import scaled_fp4_quant
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import swizzle_blockscale
from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm

from staggered_panel import identity

SITES = (("self_attn", ("q", "k", "v")), ("self_attn", ("o",)),
         ("mlp", ("gate", "up")), ("mlp", ("down",)))
SIZES = (320, 319, 288, 267, 266, 258, 257, 256, 255, 159, 156, 128, 127, 114, 35, 7)


def test(weights, names, project, workspace, gate=None, separate=False):
    def load(suffix):
        return [weights.get_tensor(n+"."+suffix) for n in names]

    def shared(suffix):
        values = load(suffix)
        if not all(torch.equal(v, values[0]) for v in values):
            raise ValueError("fused scales differ")
        return values[0]

    w = torch.cat(load("weight_packed"))
    ws = swizzle_blockscale(torch.cat(load("weight_scale")))
    scale = shared("input_global_scale")
    alpha = (scale.reciprocal()*shared("weight_global_scale").reciprocal()).reshape(())
    n, half = w.shape
    k = 2*half
    x = torch.randn((max(SIZES), k), dtype=torch.bfloat16, device="cuda")
    if gate is not None:
        x = gate
    rows = torch.arange(max(SIZES), device="cuda")[:, None]
    groups = torch.arange(k//16, device="cuda")[None, :]
    slots = ((rows//128)*(k//64)+groups//4)*512+(rows%32)*16+((rows//32)%4)*4+groups%4
    counts = []
    for m in SIZES:
        scratch = torch.empty(m*half+((m+127)//128)*128*(k//16), dtype=torch.uint8, device="cuda")
        out = torch.full((m, n), float("nan"), dtype=x.dtype, device="cuda")
        torch.cuda.synchronize()
        status = project(*(t.data_ptr() for t in (w, ws, x, out, scratch, workspace)),
                         m, n, k, scale.item(), alpha.item(), int(gate is not None))
        if status:
            raise ValueError(f"CUDA status {status}")
        if gate is not None and not separate:
            codes = torch.empty((m, half), dtype=torch.uint8, device=x.device)
            tiles = torch.empty(((m+127)//128*128, k//64), dtype=torch.int32, device=x.device)
            torch.ops._C.silu_and_mul_nvfp4_quant(codes, tiles, x[:m], scale.reshape(()))
            scales = tiles.view(torch.float8_e4m3fn)
        else:
            inputs = x[:m]
            if gate is not None:
                inputs = torch.empty((m, k), dtype=x.dtype, device=x.device)
                torch.ops._C.silu_and_mul(inputs, x[:m])
            codes, scales = scaled_fp4_quant(inputs, scale)
        ref = flashinfer_scaled_fp4_mm(codes, w, scales, ws, alpha, x.dtype, backend="cutlass")
        if m == max(SIZES):
            base, other = out, ref
        if not torch.isfinite(out).all() or not torch.isfinite(ref).all():
            raise ValueError("invalid projection")
        active = slots[:m]
        counts.append([int((scratch[:m*half] != codes.view(torch.uint8).flatten()).sum()),
                       int((scratch[m*half:][active] != scales.view(torch.uint8).flatten()[active]).sum()),
                       int((out != ref).sum()), int((out != base[:m]).sum()), int((ref != other[:m]).sum())])
    return dict(names=names, n=n, k=k, counts=counts, gated=gate is not None, separate=separate), base


def run(model, library):
    project = ctypes.CDLL(str(library.resolve())).project
    project.argtypes = [ctypes.c_void_p]*6+[ctypes.c_uint]*3+[ctypes.c_float]*2+[ctypes.c_int]
    torch.manual_seed(130)
    workspace = torch.empty(4 << 20, dtype=torch.uint8, device="cuda")
    result = dict(identity(model), vllm=vllm.__version__, torch=str(torch.__version__), sizes=SIZES, layers=[])
    checkpoint, = model.glob("*.safetensors")
    with safe_open(checkpoint, framework="pt", device=0) as weights:
        for layer in range(36):
            sites = []
            for module, parts in SITES:
                names = [f"model.layers.{layer}.{module}.{part}_proj" for part in parts]
                result_site, output = test(weights, names, project, workspace)
                sites.append(result_site)
                if parts == ("gate", "up"):
                    gate = output
                if parts == ("down",):
                    fused, _ = test(weights, names, project, workspace, gate)
                    sites.append(fused)
                    separate, _ = test(weights, names, project, workspace, gate, separate=True)
                    sites.append(separate)
            result["layers"].append(sites)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("model", "library", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--managed", action="store_true")
    args = parser.parse_args()
    if args.managed:
        from flashinfer import autotune_v2
        from flashinfer.autotune_cache import ReplayCoverage
        report = ReplayCoverage(max_records=len(SIZES)*6)
        with autotune_v2(mode="replay", replay_report=report):
            result = run(args.model, args.library)
        for sample in report.records:
            sample["cache_identity"] = sample["cache_identity"][-1]
        result["cache"] = dict(hits=report.hits, misses=report.misses, skipped=report.skipped,
                               samples=report.records)
    else:
        result = run(args.model, args.library)
    args.output.write_text(json.dumps(dict(result, managed=args.managed))+"\n")
