"""Report BF16 client throughput by active width and prompt length."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

from bf16_matrix import panel
from check_client_burst import measure_stream, read, verify
from staggered_panel import identity, schedule_digest


def cells(cases, trials):
    groups = defaultdict(list)
    for case, rows in zip(cases, trials, strict=True):
        length, = {len(ids) for ids, _ in case}
        groups[len(case), length].append((case, rows))
    return {key: measure_stream(*zip(*pairs), width=key[0])
            for key, pairs in sorted(groups.items())}


def stability(cases, trials):
    outputs = defaultdict(set)
    for case, rows in zip(cases, trials, strict=True):
        for (ids, _), row in zip(case, rows, strict=True):
            outputs[tuple(ids)].add(tuple(row["tokens"]))
    return (sum(len({x[0] for x in choices}) == 1 for choices in outputs.values()),
            sum(len(choices) == 1 for choices in outputs.values()), len(outputs))


def compare(root, model, candidate=None):
    cases = panel(model)
    expected = dict(identity(model), schedule=schedule_digest(cases))
    cfg = json.loads((model/"config.json").read_text())
    if cfg.get("quantization_config") or cfg.get("torch_dtype", cfg.get("dtype")) != "bfloat16":
        raise ValueError("expected unquantized BF16 weights")
    dim = cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
    kv = 4 * 1024 * 4 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * dim
    runs = {}
    for engine in ("muxrt", "vllm"):
        run = read(root, model.name+"-"+engine)
        verify(run, expected, engine, "bf16", kv)
        runs[engine] = cells(cases, run["trials"])
        print(model.name, engine, run["version"], run.get("layout", ""), run.get("worker", ""),
              "stable first/full/unique", *stability(cases, run["trials"]))
    if candidate:
        run = read(candidate, model.name+"-muxrt")
        verify(run, expected, "muxrt", "bf16", kv)
        base = read(root, model.name+"-muxrt")
        if any(run[k] != base[k] for k in ("layout", "plugin", "version")):
            raise ValueError("changed layout, descriptor or host version")
        updated = cells(cases, run["trials"])
        print("candidate", run["worker"], "stable first/full/unique", *stability(cases, run["trials"]))
        for key, (m, _, outputs, _) in updated.items():
            old, _, previous, _ = runs["muxrt"][key]
            changed = sum(a != b for a, b in zip(outputs, previous, strict=True))
            if changed:
                raise ValueError((model.name, key, changed, "candidate changed generated IDs"))
            if key[0] > 2 and key[1] <= 128:
                print("candidate vs previous", key, "changed sequences", changed,
                      "prefill/decode", *(f"{100*(a/b-1):+.1f}%" for a, b in zip(m[:2], old[:2])))
        runs["muxrt"] = updated
    print("width length  prefill M/V (change)  decode M/V (change)  same first/full/rows")
    for key, (m, _, outputs, _) in runs["muxrt"].items():
        v, _, stock, _ = runs["vllm"][key]
        pairs = list(zip(outputs, stock, strict=True))
        first = sum(a[0] == b[0] for a, b in pairs)
        same = sum(a == b for a, b in pairs)
        print("%d %3d" % key, *(f"{a:.1f}/{b:.1f} ({100*(a/b-1):+.1f}%)"
                                 for a, b in zip(m[:2], v[:2])), f"{first}/{same}/{len(pairs)}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    for model in args.models:
        compare(args.root, model, args.candidate)
