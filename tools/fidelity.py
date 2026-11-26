"""Observe a rendered flat+agent panel with the in-tree executor and score with the bank's pinned protocol."""

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plugins/qwen"))
from model import TextGraph


def load(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return [json.loads(line) for line in f]


@torch.inference_mode()
def observe(graph, row, ref, chunk):
    ids = row["input_ids"]
    start, end = row["target_token_span"]
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    if ref and (digest, start, ids[start:end]) != (
        ref["input_sha256"],
        ref["target_start"],
        ref["labels"],
    ):
        raise ValueError("teacher or tokenizer mismatch for " + row["id"])
    if row["logits_span"] != [start - 1, end - 1] or not 0 < start < end <= len(ids):
        raise ValueError("bad span")
    torch.cuda.synchronize()
    began = perf_counter()
    state = None
    selected = []
    for at in range(0, end - 1, chunk):
        stop = min(at + chunk, end - 1)
        h, state = graph.forward(ids[at:stop], state)
        if stop > start - 1:
            selected.append(h[max(0, start - 1 - at) :])
    hidden = torch.cat(selected)
    torch.cuda.synchronize()
    prefill = perf_counter() - began
    began = perf_counter()
    values = []
    rest = []
    gold = []
    support = []
    for i, part in enumerate(hidden.split(8)):
        j = i * 8
        lp = graph.weights.vocabulary(part).float().log_softmax(-1)
        chosen = (
            torch.tensor(ref["top_ids"][j : j + len(part)], device=lp.device)
            if ref
            else lp.topk(128).indices
        )
        values.extend(lp.gather(1, chosen).tolist())
        support.extend(chosen.tolist())
        gold.extend(
            lp.gather(
                1,
                torch.tensor(ids[start + j : start + j + len(part)], device=lp.device)[
                    :, None
                ],
            )
            .flatten()
            .tolist()
        )
        rest.extend(lp.scatter_(1, chosen, -torch.inf).logsumexp(1).tolist())
    rowtime = dict(
        id=row["id"], prefill_s=prefill, observation_s=perf_counter() - began
    )
    summary = dict(id=row["id"], input_sha256=digest, target_start=start)
    teacher = dict(
        **summary,
        labels=ids[start:end],
        top_ids=support,
        top_logp=values,
        tail=rest,
        gold=gold,
    )
    ref = ref or teacher
    positions = []
    began = perf_counter()
    kl = 0.0
    for p, q, pt, qt in zip(ref["top_logp"], values, ref["tail"], rest):
        kl += math.fsum(math.exp(a) * (a - b) for a, b in zip([*p, pt], [*q, qt]))
    rowtime.update(kl_math_s=perf_counter() - began, token_kl_sum=kl)
    for j, token in enumerate(ids[start:end]):
        positions.append(
            dict(
                target_id=token,
                top=list(zip(support[j], ref["top_logp"][j], values[j])),
                tail=[ref["tail"][j], rest[j]],
                target=[ref["gold"][j], gold[j]],
            )
        )
    return teacher, dict(**summary, positions=positions), rowtime


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "bank", "flat", "agent", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--teacher", type=Path)
    p.add_argument("--variant", type=Path)
    p.add_argument("--chunk", type=int, default=96)
    p.add_argument("--keep-mib", type=int, default=9500)
    args = p.parse_args()
    score_spec = importlib.util.spec_from_file_location(
        "bank_score", args.bank / "score.py"
    )
    scoring = importlib.util.module_from_spec(score_spec)
    score_spec.loader.exec_module(scoring)
    args.out.mkdir(parents=True, exist_ok=False)
    inputs_start = perf_counter()
    references = {r["id"]: r for r in load(args.teacher)} if args.teacher else {}
    rows = load(args.flat) + load(args.agent)
    all_start = perf_counter()
    graph = TextGraph(
        args.base,
        ROOT / "build/edge_native.so",
        "cuda",
        args.keep_mib,
        variant=args.variant,
    )
    observe(graph, rows[0], None, args.chunk)
    torch.cuda.synchronize()
    ready = perf_counter()
    times = []
    with (
        (args.out / "observations.jsonl").open("w") as output,
        gzip.open(args.out / "teacher.jsonl.gz", "wt") as cache,
    ):
        for row in rows:
            teacher, observation, time = observe(
                graph, row, references[row["id"]] if args.teacher else None, args.chunk
            )
            if not args.teacher:
                print(json.dumps(teacher, separators=(",", ":")), file=cache)
            print(json.dumps(observation, separators=(",", ":")), file=output)
            times.append(time)
    began = perf_counter()
    score = scoring.assess(args.flat, args.agent, args.out / "observations.jsonl", 128)
    score_s = perf_counter() - began
    for name, d in score["token_nll"].items():
        d["candidate_ppl"] = math.exp(d["candidate_nll"])
    report = dict(
        score=score,
        panel_and_teacher_read_s=all_start - inputs_start,
        eval_wall_s=perf_counter() - inputs_start,
        setup_warm_s=ready - all_start,
        timed_wall_s=perf_counter() - ready,
        scoring_s=score_s,
        kl_math_s=sum(t["kl_math_s"] for t in times),
        prefill_s=sum(t["prefill_s"] for t in times),
        observation_s=sum(t["observation_s"] for t in times),
        cuda_peak_mib=torch.cuda.max_memory_allocated() / 1048576,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        rows=times,
    )
    teacher_path = args.teacher or (args.out / "teacher.jsonl.gz")
    with teacher_path.open("rb") as f:
        report["teacher_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.teacher:
        (args.out / "teacher.jsonl.gz").unlink()


if __name__ == "__main__":
    main()
