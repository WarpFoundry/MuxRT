"""Diagnose first-token disagreements from a matched four-request BF16 replay."""
from argparse import ArgumentParser
import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from check_client_burst import read, verify
from vllm_runtime import bf16_kv_bytes
from client_burst import service, streamed
from readout_margin import summarize_scores
from staggered_panel import identity, schedule_digest, sequence_groups


def native(model, binary, budget, groups, targets):
    result = identity(model)
    rows = []
    with TemporaryDirectory() as work:
        raw = Path(work)/"scores.bin"
        os.environ["MUXRT_SCORE_FILE"] = str(raw)
        with service(model, binary, Path(work), result, budget=budget) as proc:
            for i, group in enumerate(groups):
                trial = streamed(proc, model, [(ids, 1) for ids, _ in group], 4*i+1)
                rounded, scores = np.fromfile(raw, dtype=np.float32).reshape(2, 4, -1)
                raw.unlink()
                for j, row in enumerate(trial):
                    rows.append(summarize_scores(rounded[j], scores[j], row["tokens"][0], targets[4*i+j]))
    result["rows"] = rows
    return result


async def reference(model, groups, targets):
    import vllm
    from answer_likelihood import external

    async def run(engine, panel, report):
        async def first(ids, index):
            params = vllm.SamplingParams(temperature=0, max_tokens=1, ignore_eos=True,
                                         detokenize=False, logprob_token_ids=targets[index])
            async for packet in engine.generate({"prompt_token_ids": ids}, params, str(index)):
                if packet.finished:
                    output, = packet.outputs
                    winner, = output.token_ids
                    scores, = output.logprobs
                    return dict(winner=winner, logprobs=[[t, scores[t].logprob] for t in targets[index]])
            raise ValueError("missing first token")
        for i, group in enumerate(panel):
            report["rows"].extend(await asyncio.gather(
                *(first(ids, 4*i+j) for j, (ids, _) in enumerate(group))))

    return await external(model, groups, True, 0, trace_runner=run, slots=4)


def main(args):
    groups, tasks = sequence_groups(args.model, args.profile, args.seed)
    expected = dict(identity(args.model), seed=args.seed, schedule=schedule_digest(groups))
    config = json.loads((args.model/"config.json").read_text())
    if config.get("quantization_config") or config.get("dtype", config.get("torch_dtype")) != "bfloat16":
        raise ValueError("expected BF16 checkpoint")
    kv = bf16_kv_bytes(config, 4)
    predictions, controls = {}, {}
    for engine in ("muxrt", "vllm"):
        for tag in ("bf16-", "bf16-reverse-"):
            run = read(args.root, tag+engine)
            verify(run, expected, engine, "bf16", kv)
            if run["gpu_memory"]["budget_mib"] != args.budget:
                raise ValueError("budget differs from replay")
            controls[engine] = run
            for key in ("single", "trials"):
                ids = [row["tokens"][0] for trial in run[key] for row in trial]
                if len(ids) != len(tasks) or predictions.setdefault(engine, ids) != ids:
                    raise ValueError("first token varied across measurements")
    targets = [sorted(set(pair)) for pair in zip(*predictions.values(), strict=True)]
    if args.check:
        report = json.loads(args.output.read_text())
        engine = report["engine"]
        if engine not in controls or [r["id"] for r in report["rows"]] != [t["id"] for t in tasks]:
            raise ValueError("score report does not match the panel")
    else:
        if args.binary:
            report = native(args.model, args.binary, args.budget, groups, targets)
            engine = "muxrt"
        else:
            report = asyncio.run(reference(args.model, groups, targets))
            engine = "vllm"
        report.update(expected, engine=engine)
    verify(report, expected, engine, "bf16", kv, max_tokens=1)
    if engine == "muxrt":
        if report["layout"] != controls[engine]["layout"] or report["native_limit_mib"] != args.budget:
            raise ValueError("native layout or budget differs")
    elif report["runtime"] != dict(controls[engine]["runtime"], max_tokens=1):
        raise ValueError("vLLM settings differ")
    if [r["winner"] for r in report["rows"]] != predictions[engine]:
        raise ValueError("instrumentation changed first tokens")
    for task, row, pair in zip(tasks, report["rows"], targets, strict=True):
        row["id"] = task["id"]
        scores = dict((item[0], item[1:]) for item in row["scores" if engine == "muxrt" else "logprobs"])
        if not set(pair) <= scores.keys() or not np.isfinite(list(scores.values())).all():
            raise ValueError("missing or invalid score")
        if engine == "muxrt":
            if scores[row["best"]][2] != 1 or row["ties"] < 1 or any(
                    values[1] > scores[row["winner"]][1] for values in scores.values()):
                raise ValueError("invalid native ranking")
        elif any(values[0] > scores[row["winner"]][0] for values in scores.values()):
            raise ValueError("invalid vLLM ranking")
        if len(pair) > 1:
            print(row)
    if not args.check:
        args.output.write_text(json.dumps(report, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("model", "profile", "root", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--budget", type=int, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate an existing diagnostic report")
    mode.add_argument("--binary", type=Path, help="readout_margin.py probe, omit for vLLM")
    main(parser.parse_args())
