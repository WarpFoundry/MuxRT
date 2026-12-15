"""Compare only greedy steps with identical prefixes, including the first split."""
from argparse import ArgumentParser
from collections import Counter
import json
import math
from pathlib import Path

from check_medium_gate import ROOT, WIDE
from check_serial import read, serial_panel


def capture(model, native, stock, raw):
    import numpy as np
    import torch
    from safetensors import safe_open
    from staggered_panel import identity

    a, b = (json.loads(p.read_text()) for p in (native, stock))
    if identity(model)["files"] != a["files"]:
        raise ValueError("different readout checkpoint")
    cfg = json.loads((model/"config.json").read_text())
    h, v = cfg["hidden_size"], cfg["vocab_size"]
    if not cfg["tie_word_embeddings"]:
        raise ValueError("expected tied head")
    key = "model.embed_tokens.weight"
    mapping = json.loads((model/"model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(model/mapping["model.norm.weight"], framework="pt", device=0) as f:
        norm = f.get_tensor("model.norm.weight").double()
    shard = mapping[key]
    with safe_open(model/shard, framework="pt", device=0) as f:
        weight = f.get_tensor(key)
    if weight.shape != (v, h) or weight.dtype != torch.bfloat16:
        raise ValueError("unexpected vocabulary matrix")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    data = np.memmap(raw, mode="c", dtype="float32").reshape(len(a["trials"])+1, 64, 2*h+v)
    records = []
    for i, ([x], [y]) in enumerate(zip(a["trials"], b["trials"], strict=True), 1):
        if x["id"] != i or y["id"] != i:
            raise ValueError("unexpected request order")
        residual = torch.from_numpy(data[i, :, :h]).cuda().double()
        inputs = torch.from_numpy(data[i, :, h:2*h]).cuda()
        scale = torch.rsqrt(residual.square().mean(1, keepdim=True)+cfg["rms_norm_eps"])
        precise = (residual*scale*norm).bfloat16()
        changes = (precise != inputs).sum(1).tolist()
        if not torch.equal(inputs, inputs.bfloat16().float()):
            raise ValueError("unrounded readout input")
        # Keep one vector per call. A batched matmul can select another reduction.
        heads = torch.cat([torch.nn.functional.linear(row[None], weight)
                           for row in inputs.bfloat16()]).float().cpu().numpy()
        refined = heads.copy()
        for j, delta in enumerate(changes):
            if delta:
                refined[j] = torch.nn.functional.linear(precise[j:j+1], weight).float().cpu().numpy()[0]
        scores = data[i, :, 2*h:]
        if not all(np.isfinite(matrix).all() for matrix in (scores, heads, refined)):
            raise ValueError("non-finite score")
        if scores.argmax(1).tolist() != x["tokens"]:
            raise ValueError("probe shifted the native winner")
        rows = []
        for j, (left, right, top) in enumerate(zip(x["tokens"], y["tokens"], y["margins"], strict=True)):
            s, t = scores[j], heads[j]
            rows.append(dict(stock=top, native=[[k, float(s[k]), float(t[k])] for k, _ in top],
                             ties=int((s == s.max()).sum()), head=int(t.argmax()),
                             rms_changes=changes[j], refined=int(refined[j].argmax()),
                             differences=int((s != t).sum())))
            if left != right:
                break
        records.append(rows)
    for run in (a, b):
        run["trials"] = [row["tokens"] for row, in run["trials"]]
    return dict(native=a, stock=b, rows=records, torch=str(torch.__version__))


def check(result):
    a, b = result["native"], result["stock"]
    for run, name in ((a, "bf16-wide"), (b, "bf16-vllm")):
        ref = read(ROOT, name)
        if run is a:
            if ref["worker"] != WIDE:
                raise ValueError("wrong native reference")
            ref["worker"] = run["worker"]
        ref["trials"] = [row["tokens"] for row, in ref["trials"]]
        if run != ref:
            raise ValueError("score probe changed "+name)
    if result["torch"] != b["runtime"]["reduction"]["torch"]:
        raise ValueError("different torch reference")
    panel = serial_panel(a["tokenizer"])
    counts = Counter()
    for case, x, y, rows in zip(panel, a["trials"], b["trials"], result["rows"], strict=True):
        split = next((j for j, pair in enumerate(zip(x, y)) if pair[0] != pair[1]), None)
        if len(rows) != (64 if split is None else split+1):
            raise ValueError("invalid shared prefix")
        for j, row in enumerate(rows):
            p = dict(row["stock"])
            s = {k: v for k, v, _ in row["native"]}
            t = {k: v for k, _, v in row["native"]}
            l, r = x[j], y[j]
            if (len(row["stock"]) != 5 or len(row["native"]) != 5
                    or len(p) != 5 or set(s) != set(p) or l not in s or r not in p
                    or not all(map(math.isfinite, [*p.values(), *s.values(), *t.values()]))
                    or p[r] != max(p.values()) or s[l] != max(s.values())
                    or row["ties"] < list(s.values()).count(s[l])):
                raise ValueError("invalid candidate scores")
            if (s != t or row["head"] != l or not 0 <= row["differences"] <= 151936
                    or not 0 <= row["rms_changes"] <= 2560):
                raise ValueError("readout reference changed")
            counts["steps"] += 1
            counts["native ties"] += row["ties"] > 1
            counts["stock ties"] += list(p.values()).count(p[r]) > 1
            counts["head changes"] += row["head"] != l
            counts["RMS changes"] += row["rms_changes"]
            counts["refined winner changes"] += row["refined"] != l
            counts["different logits"] += row["differences"]
            if l != r:
                if row["rms_changes"] or row["refined"] != l:
                    raise ValueError("final normalization changed at split")
                counts["splits"] += 1
                print(len(case[0][0]), j+1, l, r, s[l]-s[r], round(p[l]-p[r], 6), t[l]-t[r], row["head"], row["refined"])
    rows = result["rows"]
    if rows != rows[::-1]:
        raise ValueError("score capture changed on reverse pass")
    print(counts)
    return counts


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--capture", nargs=4, type=Path, metavar=("MODEL", "NATIVE", "STOCK", "RAW"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.capture) != bool(args.output):
        parser.error("--capture and --output must be used together")
    if args.capture:
        result = capture(*args.capture)
        check(result)
        args.output.write_text(json.dumps(result)+"\n")
    else:
        check(read(ROOT, "bf16-scores"))
