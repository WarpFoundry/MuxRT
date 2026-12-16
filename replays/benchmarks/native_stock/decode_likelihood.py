"""Feed canonical answers back after reading the actual greedy choice and unmasked scores."""
from argparse import ArgumentParser
from hashlib import sha256
import asyncio
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from answer_likelihood import external, identity, prompts, reduction_receipt, schedule_digest
from readout_margin import build
from rms_trees import replace

PICK = "                        *rows[i].greedy_token=int(~unsigned(picks[i-first]));"
PROBE = """
                        require(rows.size()==1 && outputs==1,"expected one greedy choice");
                        static std::ifstream targets(std::getenv("MUXRT_TARGETS"));
                        int target;
                        require(bool(targets>>target) && target>=0 && unsigned(target)<s.vocab,"bad target");
                        std::vector<float> observed(s.vocab);
                        auto bytes=s.vocab*sizeof(float);
                        check(cudaMemcpy(observed.data(),scores,bytes,cudaMemcpyDeviceToHost));
                        std::ofstream file(std::getenv("MUXRT_SCORE_FILE"),std::ios::binary|std::ios::app);
                        int info[]={*rows[i].greedy_token,int(replay)};
                        file.write(reinterpret_cast<const char*>(info),sizeof(info));
                        file.write(reinterpret_cast<const char*>(observed.data()),bytes);
                        file.close();
                        require(bool(file),"score dump failed");
                        *rows[i].greedy_token=target;
"""


def instrument(source):
    return replace(source, PICK, PICK+PROBE)


def native(model, binary, panel, folder, *, slots=2):
    import numpy as np
    target = folder/"model"
    raw = folder/"scores.bin"
    targets = folder/"targets"
    targets.write_text(" ".join(str(t) for *_, answer in panel for t in answer))
    options = ["--max-sessions", str(slots)] if slots != 2 else []
    subprocess.run([binary, "import", model, target, *options], check=True, stdout=subprocess.DEVNULL)
    catalog = subprocess.check_output([binary, "resolve", target/"deploy.json"])
    plan, = json.loads(catalog)["plans"]
    job = folder/"live.json"
    job.write_bytes(catalog)
    result = dict(worker=sha256((target/"package/worker").read_bytes()).hexdigest(),
                  layout=plan["options"]["muxrt_resident_layout"], rows=[], graphs=[])
    result.update(reduction_receipt(target, plan))
    package = json.loads((target/"package/muxrt_model.json").read_text())
    result.update(sessions=plan["max_sessions"], context=package["targets"]["cuda"]["context"])
    vocab = json.loads((model/"config.json").read_text())["vocab_size"]
    dtype = np.dtype([("winner", "<i4"), ("graph", "<i4"), ("logits", "<f4", (vocab,))])
    with subprocess.Popen([binary, "run", job], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=dict(os.environ, MUXRT_SCORE_FILE=str(raw), MUXRT_TARGETS=str(targets))) as proc:
        for i, (_, _, _, ids, answer) in enumerate(panel):
            request = dict(id=str(i), model=model.name, task="generate",
                           input=dict(input_ids=ids, max_new_tokens=len(answer)))
            print(json.dumps(request), file=proc.stdin, flush=True)
            response = json.loads(proc.stdout.readline())
            if response["id"] != str(i) or response["ok"]["token_ids"] != answer:
                raise ValueError("wrong forced tokens")
            records = np.fromfile(raw, dtype)
            raw.unlink()
            for row, token in zip(records, answer, strict=True):
                scores = row["logits"].astype(np.float64)
                winner = int(row["winner"])
                if winner != scores.argmax():
                    raise ValueError("incorrect readout")
                relative = scores-scores[winner]
                log_z = float(np.log(np.exp(relative).sum()))
                result["rows"].append([winner, token, float(log_z-relative[token]), log_z])
                result["graphs"].append(int(row["graph"]))
        proc.stdin.close()
        if proc.wait(timeout=30):
            raise RuntimeError("worker failed")
    return result


def seeded_answers(model, seed):
    from tokenizers import Tokenizer
    from staggered_panel import quality_rows

    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    panel = []
    for label, column in zip(("short", "lookup"), quality_rows(model, quality_seed=seed), strict=True):
        for row in column:
            target = tok.encode(row["answer"], add_special_tokens=False).ids
            if not target or len(row["tokens"])+len(target) > 1024:
                raise ValueError("invalid answer budget")
            panel.append((seed, label, row["id"], row["tokens"], target))
    return panel


def top_token(scores, limit):
    # Forced tokens may appear first even when a smaller ID ties them.
    peak = max(x.logprob for x in scores.values())
    tied = sorted(t for t, x in scores.items() if x.logprob == peak)
    if len(tied) >= limit:
        raise ValueError("cannot resolve truncated top-token tie")
    return tied


async def trace(engine, panel, result):
    import vllm
    result["trace"] = engine.vllm_config.model_config.enable_trace_replay
    result["ties"] = []
    limit = 8
    lengths = result["runtime"]["max_tokens"] = []
    for i, (_, _, _, ids, answer) in enumerate(panel):
        sampling = vllm.SamplingParams(temperature=0, max_tokens=len(answer), ignore_eos=True,
                                       detokenize=False, logprobs=limit, trace_decode_token_ids=answer)
        lengths.append(sampling.max_tokens)
        async for packet in engine.generate({"prompt_token_ids": ids}, sampling, str(i)):
            if packet.finished:
                output, = packet.outputs
                if list(output.token_ids) != answer:
                    raise ValueError("vLLM trace mismatch")
                for scores, token in zip(output.logprobs, answer, strict=True):
                    tied = top_token(scores, limit)
                    if len(tied) > 1:
                        result["ties"].append([len(result["rows"]), tied])
                    winner = tied[0]
                    result["rows"].append([winner, token, -scores[token].logprob, -scores[winner].logprob])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--native", type=Path)
    mode.add_argument("--vllm", choices=("full", "observe"))
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--terminal-profile", type=Path, help="short and inventory answers including stop tokens")
    inputs.add_argument("--answer-seed", type=int, help="matched four-slot client answer prefixes")
    inputs.add_argument("--corpus", action="store_true", help="use fixed document continuations")
    parser.add_argument("--free-mib", type=int, help="native SM120 memory pressure fixture")
    args = parser.parse_args()
    if args.free_mib is not None and not args.native:
        parser.error("--free-mib requires --native")
    if args.build:
        args.output.mkdir()
        build(args.output, args.path, transform=instrument)
    else:
        slots = 4 if args.terminal_profile or args.answer_seed is not None else 2
        if args.terminal_profile:
            from terminal_answers import prefixes
            panel = prefixes(args.path, args.terminal_profile)
        elif args.answer_seed is not None:
            panel = seeded_answers(args.path, args.answer_seed)
        elif args.corpus:
            from corpus_likelihood import passages
            panel = list(passages(args.path))
        else:
            panel = list(prompts(args.path))
        if args.native:
            with TemporaryDirectory() as folder:
                if args.free_mib is None:
                    result = native(args.path, args.native, panel, Path(folder), slots=slots)
                else:
                    from native_layout_contention import pressure
                    with pressure(args.free_mib) as free:
                        result = native(args.path, args.native, panel, Path(folder), slots=slots)
                    result["free_mib"] = free
        else:
            result = asyncio.run(external(args.path, panel, args.vllm == "full", 0, trace_runner=trace, slots=slots))
        result.update(identity(args.path), schedule=schedule_digest(panel))
        args.output.write_text(json.dumps(result)+"\n")
