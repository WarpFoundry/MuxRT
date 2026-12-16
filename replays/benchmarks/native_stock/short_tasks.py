"""Replay all short tasks in two- or four-way bursts, separately from the mixed panel."""
import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from check_client_burst import measure_stream, read, verify
from client_burst import service, streamed
from staggered_panel import identity, quality_rows, schedule_digest
from vllm_runtime import bf16_kv_bytes

SEED = 408024
ORDER = ("stock", "tile", "vllm", "vllm", "tile", "stock")


def capture(root, model, panel, expected, stock, tile):
    binaries = dict(stock=stock, tile=tile, vllm=None)
    root.mkdir()
    for i, name in enumerate(ORDER):
        binary = binaries[name]
        run = dict(expected, engine="muxrt" if binary else "vllm")
        with TemporaryDirectory() as tmp, service(model, binary, Path(tmp), run) as proc:
            streamed(proc, model, panel[0], 0)
            run["trials"] = [streamed(proc, model, group, j*len(group))
                             for j, group in enumerate(panel, 1)]
        with gzip.open(root / f"{i}-{name}.json.gz", "xt") as f:
            json.dump(run, f, separators=(",", ":"))
        print(i, name, flush=True)


def audit(root, model, tasks, panel, expected, projection_cache=False):
    kv_bytes = bf16_kv_bytes(json.loads((model/"config.json").read_text()), 4)
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    configs, scores, throughput = {}, [], []
    control = None
    for i, name in enumerate(ORDER):
        run = read(root, f"{i}-{name}")
        trials = run.pop("trials")
        verify(run, expected, "vllm" if name == "vllm" else "muxrt", "bf16", kv_bytes)
        if configs.setdefault(name, run) != run:
            raise ValueError("configuration changed across orders")
        rates, _, tokens, early = measure_stream(panel, trials, len(panel[0]))
        if name != "vllm":
            if control is None:
                control = tokens
            if tokens != control:
                raise ValueError("native token drift")
        correct = set()
        for row, task in zip(tokens, tasks, strict=True):
            text = tokenizer.decode(row, skip_special_tokens=False)
            answer = text.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()
            if answer.replace(", ", ",") == task["answer"]:
                correct.add(task["id"])
        scores.append(correct)
        throughput.append(rates)
        first = [row["ns"][0]/1e6 for group in trials for row in group]
        p95 = sorted(first)[(95*len(first)-1)//100]
        print(i, name, [round(x, 2) for x in rates], "early", early, "score", len(correct),
              "TTFT mean/p95 ms", round(sum(first)/len(first), 2), round(p95, 2))
    if configs["tile"]["worker"] == configs["stock"]["worker"]:
        raise ValueError("same worker")
    if projection_cache:
        if (configs["stock"]["layout"], configs["tile"]["layout"]) != ("gate-cache-36", "projection-cache-36"):
            raise ValueError("expected full gate and projection layouts")
    elif configs["tile"]["layout"] != configs["stock"]["layout"]:
        raise ValueError("native layout changed")
    if any(configs["tile"][key] != configs["stock"][key] for key in ("version", "sessions", "context")):
        raise ValueError("native deployment differs")
    passed = True
    for v, t, base in ((2, 1, 0), (3, 4, 5)):
        passed &= scores[v] <= scores[t] and all(throughput[t][i] > throughput[v][i] for i in (0, 1))
        for k in (base, v):
            print("tile vs", ORDER[k], "gain %",
                  [round(100*(x/y-1), 2) for x, y in zip(throughput[t], throughput[k], strict=True)])
        print("lost", sorted(scores[v]-scores[t]), "gained", sorted(scores[t]-scores[v]))
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--width", choices=(2, 4), type=int, default=4,
                        help="active requests per burst with four slots reserved")
    parser.add_argument("--require-gains", action="store_true",
                        help="require both phase gains and retention of vLLM answers in both orders")
    parser.add_argument("--stock", type=Path)
    parser.add_argument("--tile", type=Path)
    parser.add_argument("--projection-cache", action="store_true",
                        help="compare the full gate and full projection caches on SM120")
    args = parser.parse_args()
    tasks, _ = quality_rows(args.model, quality_seed=SEED)
    rows = [(t["tokens"], 64) for t in tasks]
    panel = [rows[i:i+args.width] for i in range(0, len(rows), args.width)]
    # The original four-way workload used two separate opening pairs.
    # Only width two guarantees one eligible projection on newer workers.
    if len(rows) != 32 or any(not 32 <= sum(len(x) for x, _ in rows[i:i+2]) <= 128
                              for i in range(0, len(rows), 2)):
        raise ValueError("unexpected short workload")
    expected = dict(identity(args.model), seed=SEED, schedule=schedule_digest(panel))
    if args.stock or args.tile:
        if not args.stock or not args.tile:
            parser.error("capture needs both executables")
        capture(args.root, args.model, panel, expected, args.stock, args.tile)
    passed = audit(args.root, args.model, tasks, panel, expected, args.projection_cache)
    if args.require_gains and not passed:
        raise SystemExit(1)
