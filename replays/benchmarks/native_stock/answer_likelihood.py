"""Measure canonical answer likelihood by replaying identical ground-truth prefixes."""
from argparse import ArgumentParser
import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer

from staggered_panel import identity, quality_rows, reduction_receipt, schedule_digest

PROBE = """
                if (outputs) {
                    require(rows.size()==1 && outputs==1 && pick,"single greedy score probe only");
                    std::vector<float> observed(s.vocab);
                    auto bytes=s.vocab*sizeof(float);
                    check(cudaMemcpy(observed.data(),scores,bytes,cudaMemcpyDeviceToHost));
                    std::ofstream file(std::getenv("MUXRT_SCORE_FILE"),std::ios::binary);
                    file.write(reinterpret_cast<const char*>(observed.data()),bytes);
                    require(bool(file),"score dump failed");
                }
"""


def prompts(model):
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    for held in (False, True):
        for label, column in zip(("short", "lookup"), quality_rows(model, holdout=held), strict=True):
            for item in column:
                answer = tok.encode(item["answer"], add_special_tokens=False).ids
                if not answer or len(item["tokens"])+len(answer) > 1024:
                    raise ValueError("answer outside context")
                yield (held, label, item["id"], item["tokens"], answer)


def queries(panel):
    for _, _, _, ids, answer in panel:
        for i, target in enumerate(answer):
            yield ids+answer[:i], target


def native(model, binary, panel, folder, cap):
    import numpy as np
    vocab = json.loads((model/"config.json").read_text())["vocab_size"]
    target = folder/"model"
    raw = folder/"scores.bin"
    subprocess.run([binary, "import", model, target], check=True, stdout=subprocess.DEVNULL)
    catalog = subprocess.check_output([binary, "resolve", target/"deploy.json"])
    plan, = json.loads(catalog)["plans"]
    job = folder/"live.json"
    job.write_bytes(catalog)
    result = dict(worker=sha256((target/"package/worker").read_bytes()).hexdigest(),
                  layout=plan["options"]["muxrt_resident_layout"], rows=[])
    result.update(reduction_receipt(target, plan))
    with subprocess.Popen([binary, "run", job], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=dict(os.environ, MUXRT_SCORE_FILE=str(raw))) as proc:
        for i, (ids, token) in enumerate(queries(panel)):
            request = dict(id=str(i), model=model.name, task="generate",
                           input=dict(input_ids=ids, max_new_tokens=1))
            if cap:
                request["trace"] = True
            if cap and len(ids) > cap:
                request["input"]["prefill_chunk"] = cap
            print(json.dumps(request), file=proc.stdin, flush=True)
            response = json.loads(proc.stdout.readline())
            winner, = response["ok"]["token_ids"]
            if cap:
                times = [s["resources"]["cached_tokens"] for s in response["trace"] if s["phase"] == "prefill"]
                result.setdefault("cached", []).append(times)
            scores = np.fromfile(raw, np.float32).astype(np.float64)
            raw.unlink()
            if response["id"] != str(i) or len(scores) != vocab or winner != scores.argmax():
                raise ValueError("incorrect readout")
            relative = scores-scores[winner]
            log_z = float(np.log(np.exp(relative).sum()))
            result["rows"].append([winner, token, float(log_z-relative[token]), log_z])
        proc.stdin.close()
        if proc.wait(timeout=30):
            raise RuntimeError("worker failed")
    return result


async def external(model, panel, full, cap, *, trace_runner=None, slots=2):
    from types import SimpleNamespace
    import vllm
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm_runtime import bf16_kv_bytes, engine_options, runtime_settings

    config = json.loads((model/"config.json").read_text())
    kv = bf16_kv_bytes(config, slots)
    options = engine_options(16, "full" if full else "observe")
    if trace_runner:
        options.update(enable_trace_replay=True)
    if cap:
        options.update(max_num_batched_tokens=cap, enable_chunked_prefill=True)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=str(model), dtype="bfloat16", max_model_len=1024, max_num_seqs=slots,
        kv_cache_memory_bytes=kv, enable_prefix_caching=False,
        skip_tokenizer_init=True, **options))
    try:
        params = vllm.SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, detokenize=False)
        settings = runtime_settings(SimpleNamespace(llm_engine=engine), params)
        settings["reduction"], = await engine.collective_rpc("reduction_profile")
        cfg = engine.vllm_config.scheduler_config
        result = dict(version=vllm.__version__, runtime=settings, cap=cfg.max_num_batched_tokens,
                      chunked=cfg.enable_chunked_prefill, rows=[])
        if trace_runner:
            await trace_runner(engine, panel, result)
            return result
        for i, (ids, token) in enumerate(queries(panel)):
            sampling = vllm.SamplingParams(temperature=0, max_tokens=1, ignore_eos=True,
                                           detokenize=False, logprob_token_ids=[token])
            async for packet in engine.generate({"prompt_token_ids": ids}, sampling, str(i)):
                if packet.finished:
                    output, = packet.outputs
                    winner, = output.token_ids
                    scores, = output.logprobs
                    result["rows"].append([winner, token, -scores[token].logprob, -scores[winner].logprob])
            if len(result["rows"]) != i+1:
                raise ValueError("missing score")
        return result
    finally:
        engine.shutdown()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="source CLI for build, checkpoint for scoring")
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--native", type=Path, help="instrumented CLI")
    mode.add_argument("--vllm", choices=("full", "observe"))
    parser.add_argument("--cap", type=int, choices=(0, 128, 320), default=0)
    args = parser.parse_args()
    if args.build:
        from readout_margin import build
        args.output.mkdir()
        build(args.output, args.path, PROBE)
    else:
        panel = list(prompts(args.path))
        result = identity(args.path)
        result["schedule"] = schedule_digest(panel)
        if args.native:
            with TemporaryDirectory() as tmp:
                result.update(native(args.path, args.native, panel, Path(tmp), args.cap))
                if args.cap:
                    result["cap"] = args.cap
        else:
            result.update(asyncio.run(external(args.path, panel, args.vllm == "full", args.cap)))
        args.output.write_text(json.dumps(result)+"\n")
