"""Replay the first three vLLM attention calls on the native span kernel."""
from argparse import ArgumentParser
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

from check_serial_cache import ROOT, read, serial_panel, turns


def capture(folder, library):
    import torch

    run = json.loads((folder/"attention.json").read_text())
    run["trials"] = [r["tokens"] for r, in run["trials"]]
    if run != read(ROOT, "bf16-scores")["stock"]:
        raise ValueError("attention probe changed stock output")
    panel = serial_panel(run["files"]["tokenizer.json"])
    replay = ct.CDLL(str(library.resolve())).replay
    ptr = ct.c_void_p
    replay.argtypes = [ptr]*6+[ct.c_uint, ptr]
    pos = torch.zeros((1024, 2), dtype=torch.int32, device="cuda")
    pos[:, 1] = torch.arange(1024, device="cuda")
    pages = torch.arange(64, dtype=torch.int32, device="cuda")
    q, k, v, out = [torch.zeros((1024, d), dtype=torch.bfloat16, device="cuda")
                    for d in (4096, 1024, 1024, 4096)]
    native = json.loads((folder/"q.json").read_text())
    native["trials"] = [r["tokens"] for r, in native["trials"]]
    rows = []
    with (folder/"attention.bin").open("rb") as src, (folder/"q.bin").open("rb") as queries:
        for i, j, _, cache in turns(folder/"stock.bin", panel):
            n = cache.shape[2]
            if j or n <= 4:
                continue
            for layer in range(3):
                if struct.unpack("<II", src.read(8)) != (n, layer):
                    raise ValueError("unexpected attention call")
                data = np.fromfile(src, dtype=np.uint16, count=n*10240)
                query, key, value, target = np.split(data, [n*4096, n*5120, n*6144])
                for index, matrix in enumerate((key, value)):
                    if not np.array_equal(matrix, cache[layer, index].ravel()):
                        raise ValueError("KV differs from cache replay")
                for dest, matrix in zip((q, k, v), (query, key, value)):
                    dest[:n].copy_(torch.from_numpy(matrix.reshape(n, -1)).view(torch.bfloat16))
                status = replay(*(a.data_ptr() for a in (pos, pages, q, k, v, out)),
                                n, torch.cuda.current_stream().cuda_stream)
                if status:
                    raise RuntimeError(status)
                actual = out[:n].view(torch.uint16).cpu().numpy()
                errors = (actual != target.reshape(n, -1)).sum(axis=1)
                observed = np.fromfile(queries, dtype=np.uint16, count=n*4096)
                changed = (observed.reshape(n, -1) != query.reshape(n, -1)).sum(axis=1)
                rows.append(dict(n=n, layer=layer, digest=sha256(data).hexdigest(),
                                 queries=changed.tolist(),
                                 errors=errors.tolist()))
        if src.read(1) or queries.read(1):
            raise ValueError("unexpected trailing attention data")
    return dict(stock=run, native=native, rows=rows)


def check(result):
    ref = read(ROOT, "bf16-scores")
    ref["native"]["worker"] = result["native"]["worker"]
    if result["stock"] != ref["stock"] or result["native"] != ref["native"]:
        raise ValueError("different baseline")
    panel = serial_panel(ref["native"]["tokenizer"])
    groups = []
    for i, ((ids, _),) in enumerate(panel):
        if len(ids) <= 4:
            continue
        group = result["rows"][len(groups)*3:len(groups)*3+3]
        for layer, row in zip(range(3), group, strict=True):
            errors = row["errors"]+row["queries"]
            if (row["n"] != len(ids) or row["layer"] != layer or len(errors) != 2*len(ids)
                    or not 0 <= min(errors) <= max(errors) <= 4096):
                raise ValueError("invalid attention comparison")
        groups.append(group)
        if len(ref["rows"][i]) < 64:
            print("split", len(ids), [row["queries"][:4] for row in group])
    if len(result["rows"]) != len(groups)*3 or groups != groups[::-1]:
        raise ValueError("nonrepeatable attention")
    totals = [sum(sum(row["errors"]) for row in layer) for layer in zip(*groups)]
    print("attention differences", totals)
    print("query differences", [sum(sum(row["queries"]) for row in layer) for layer in zip(*groups)])
    return totals


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, nargs=2, metavar=("FOLDER", "LIBRARY"))
    args = parser.parse_args()
    if args.capture:
        result = capture(*args.capture)
        check(result)
        (args.capture[0]/"attention-summary.json").write_text(json.dumps(result)+"\n")
    else:
        check(read(ROOT, "bf16-attention"))
