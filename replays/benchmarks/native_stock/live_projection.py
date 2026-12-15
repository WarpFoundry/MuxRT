"""Compare live CUDA projections and replay sparse differences in a private worker."""
from argparse import ArgumentParser
from contextlib import ExitStack, nullcontext
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
from tempfile import TemporaryDirectory

from rms_oracle import ROOT
from rms_trees import replace
from staggered_panel import identity, quality_rows


def build(binary, folder):
    plugin = folder/"extensions/dense-cuda"
    shutil.copytree(ROOT/"extensions/dense-cuda", plugin)
    shutil.copy(Path(__file__).with_suffix(".cuh"), plugin)
    header = plugin/"full_window.cuh"
    src = replace(header.read_text(), "namespace dense::window {", """#include <sys/socket.h>
#include <sys/un.h>
#include "live_projection.cuh"
namespace dense::window {""")
    for line, dims in (
        ("packed_input(b.q,qd+2*kd);", "qd+2*kd,h"),
        ("packed_input(b.gate,2*inner);", "2*inner,h"),
        ("project(b.o,reinterpret_cast<B*>(attention),h,qd,probe);", "h,qd"),
        ("fp4.product<true>(b.down.fp4,out,out,h,inner,n,reinterpret_cast<unsigned char*>(scratch));", "h,inner"),
    ):
        src = replace(src, line, line+f"\n            if (span && b.q.fp4.codes) compare_projection_bytes(n,{dims},scratch,out);")
    header.write_text(src)
    (folder/"src").symlink_to(ROOT/"src", target_is_directory=True)
    (folder/"bin").mkdir()
    shutil.copy2(binary, folder/"bin/muxrt")
    try:
        subprocess.run(["sh", "extensions/dense-cuda/build.sh", "plugins"], cwd=folder, check=True)
    finally:
        (folder/"src").unlink()


def direct_bf16(value):
    """Round finite FP64 projections to BF16 without a false FP32 tie."""
    import torch
    if value.dtype != torch.float64:
        raise ValueError("expected FP64 projection")
    narrowed = value.float()
    midpoint = (narrowed.view(torch.int32) & 0xffff) == 0x8000
    residual = value-narrowed.double()
    toward = torch.copysign(torch.full_like(narrowed, torch.inf), residual.float())
    adjusted = torch.where(midpoint & (residual != 0), torch.nextafter(narrowed, toward), narrowed)
    return adjusted.bfloat16()


def run(binary, model, folder, down_library=None, *, legacy_rounding=False):
    import torch
    import vllm
    from flashinfer import autotune_v2
    from flashinfer.autotune_cache import ReplayCoverage
    from projection_shapes import SITES, safe_open, swizzle_blockscale, flashinfer_scaled_fp4_mm
    from tokenizers import Tokenizer

    target = folder/"model"
    subprocess.run([binary, "import", model, target], check=True, stdout=subprocess.DEVNULL)
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    stops = [tok.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")]
    result = dict(identity(model), worker=sha256((target/"package/worker").read_bytes()).hexdigest(),
                  vllm=vllm.__version__, trials=[])
    if not legacy_rounding:
        result["reference_rounding"] = "fp64-to-bf16"
    checkpoint, = model.glob("*.safetensors")
    matrices = []
    with safe_open(checkpoint, framework="pt", device=0) as weights:
        for layer in range(36):
            for module, parts in SITES:
                def load(suffix):
                    return [weights.get_tensor(f"model.layers.{layer}.{module}.{p}_proj.{suffix}") for p in parts]

                def shared(suffix):
                    values = load(suffix)
                    if not all(torch.equal(v, values[0]) for v in values):
                        raise ValueError("different global scale")
                    return values[0]

                w = torch.cat(load("weight_packed"))
                ws = swizzle_blockscale(torch.cat(load("weight_scale")))
                alpha = shared("input_global_scale").reciprocal()*shared("weight_global_scale").reciprocal()
                matrices.append((w, ws, alpha.reshape(())))

    levels = [0, .5, 1, 1.5, 2, 3, 4, 6]
    table = torch.tensor(levels+[-x for x in levels], dtype=torch.float64, device="cuda")

    def decode(codes, scales, rows):
        # Invert the 128-row swizzle for the selected rows only.
        groups = codes.shape[1]//8
        g = torch.arange(groups, device="cuda")[None, :]
        r = rows[:, None]
        slot = ((r//128)*(groups//4)+g//4)*512+(r%32)*16+((r//32)%4)*4+g%4
        local = scales.view(torch.uint8).flatten()[slot].view(torch.float8_e4m3fn).float()
        raw = codes[rows].long()
        vals = table[torch.stack((raw & 15, raw >> 4), dim=2)].reshape(len(rows), groups, 16)
        return vals*local[:, :, None]

    if down_library:
        result["library"] = sha256(down_library.read_bytes()).hexdigest()
        down = ctypes.CDLL(str(down_library.resolve())).down
        down.argtypes = [ctypes.c_void_p]*5+[ctypes.c_uint, ctypes.c_float]
        workspace = torch.empty(4 << 20, dtype=torch.uint8, device="cuda")

    def compare(peer, stream, matrix, rows, patch):
        w, ws, alpha = matrix
        m, n, k = struct.unpack("=III", stream.read(12))
        if (m, n, k) != (rows, w.shape[0], w.shape[1]*2):
            raise ValueError(f"unexpected projection {m} {n} {k}")
        end = m*k//2
        offset = end+((m+127)//128)*128*(k//16)
        buf = bytearray(offset+m*n*2)
        if stream.readinto(buf) != len(buf):
            raise ValueError("missing projection")
        if down_library and k != 9728:
            peer.sendall(struct.pack("=I", 0))
            return []
        data = torch.frombuffer(buf, dtype=torch.uint8).cuda()
        codes = data[:end].reshape(m, -1)
        scales = data[end:offset].view(torch.float8_e4m3fn).reshape(-1, k//16)
        native = data[offset:].view(torch.int16)
        if down_library:
            ref = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
            torch.cuda.synchronize()
            if down(*(t.data_ptr() for t in (w, ws, data, ref, workspace)), m, alpha.item()):
                raise RuntimeError("private down projection failed")
        else:
            ref = flashinfer_scaled_fp4_mm(codes, w, scales, ws, alpha, torch.bfloat16, backend="cutlass")
        expected = ref.view(torch.int16).flatten()
        idx = (native != expected).nonzero().flatten()
        edits = []
        if len(idx):
            left = decode(codes, scales, idx//n)
            right = decode(w, ws, idx%n)
            value = (left*right).sum((1, 2))*alpha.double()
            oracle = (value.float().bfloat16() if legacy_rounding else direct_bf16(value)).view(torch.int16)
            edits = [[i, a & 65535, b & 65535, c & 65535] for i, a, b, c in zip(
                idx.tolist(), native[idx].tolist(), expected[idx].tolist(), oracle.tolist(), strict=True)]
        if patch:
            peer.sendall(struct.pack("=I", len(edits))+b"".join(struct.pack("=II", i, b) for i, _, b, _ in edits))
        else:
            peer.sendall(struct.pack("=I", 0))
        return edits

    address = str(folder/"observer")
    env = dict(os.environ, MUXRT_LIVE_PROJECTION=address)
    tasks = [task for task in quality_rows(model, holdout=True)[1] if len(task["tokens"]) == 751]
    arms = ((), (3,)) if down_library else ((), (1,), (3,), (1, 3))
    cases = [(task, patch) for task in tasks for patch in arms]
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(address)
        server.listen(1)
        server.settimeout(60)
        with subprocess.Popen([binary, "run", target/"deploy.json"], env=env, text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc, ExitStack() as stack:
            for index, (task, patch) in enumerate(cases):
                ids = task["tokens"]
                request = dict(id=str(index), model=model.name, task="generate",
                               input=dict(input_ids=ids, max_new_tokens=64, stop_ids=stops))
                print(json.dumps(request), file=proc.stdin, flush=True)
                if index == 0:
                    peer, _ = server.accept()
                    stack.callback(peer.close)
                    peer.settimeout(60)
                    stream = stack.enter_context(peer.makefile("rb"))
                report = ReplayCoverage(max_records=len(matrices))
                edits = []
                with nullcontext() if down_library else autotune_v2(mode="replay", replay_report=report):
                    for i, matrix in enumerate(matrices):
                        rows = 1 if i >= 141 else len(ids)
                        edits.append(compare(peer, stream, matrix, rows, i % 4 in patch))
                answer = json.loads(proc.stdout.readline())["ok"]["token_ids"]
                print(index, answer, sum(map(len, edits)), report.hits, flush=True)
                if not down_library and (report.hits != len(matrices) or report.misses or report.skipped
                        or any(s["runner"] != "CutlassFp4GemmRunner" for s in report.records)):
                    raise ValueError("unexpected projection selection")
                result["trials"].append(dict(item=task["id"], prompt=sha256(json.dumps(ids).encode()).hexdigest(),
                                             patch=patch, tokens=answer, edits=edits,
                                             tactics=[s["selected_tactic"] for s in report.records]))
            proc.stdin.close()
            if proc.wait(timeout=30):
                raise RuntimeError("worker failed")
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--down-library", type=Path)
    parser.add_argument("--legacy-rounding", action="store_true",
                        help="reproduce archived FP64 through FP32 to BF16 diagnostic values")
    args = parser.parse_args()
    if args.model:
        with TemporaryDirectory() as tmp:
            result = run(args.binary, args.model, Path(tmp), args.down_library, legacy_rounding=args.legacy_rounding)
            args.output.write_text(json.dumps(result)+"\n")
    else:
        build(args.binary, args.output.resolve())
