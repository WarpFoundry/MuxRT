"""Submit independent timed arrivals to vLLM's asynchronous generation API."""
import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

from staggered_panel import four_panel, extended_panel, identity, paired_lengths, schedule, schedule_digest, serial_panel
from vllm_runtime import engine_options, runtime_settings


async def run(model, cap, quality, *, holdout=False, validation=False, quality_seed=None,
        extended=False, four=False, first_token=False, isolated=False, dispatch=False, full=False,
              serial=False, peers=False, scores=False, cache_dump=None):
    if first_token and isolated:
        raise ValueError("choose one isolated control")
    if (first_token or isolated) and not four:
        raise ValueError("isolated controls require --four")
    if extended and not serial:
        raise ValueError("extended context requires serial timing")
    if (quality_seed is not None or validation) and not quality:
        raise ValueError("seeded panels require quality mode")
    import vllm
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    result = identity(model)
    config = json.loads((model/"config.json").read_text())
    # BF16 keys and values, no prefix sharing.
    context = 4096 if extended else 1024
    sequences = 4 if four else 2
    kv_bytes = sequences*context*2*2*config["num_hidden_layers"]*config["num_key_value_heads"]*config["head_dim"]
    if scores and not serial:
        raise ValueError("score capture requires --serial")
    if serial and (cap or quality or holdout or dispatch):
        raise ValueError("serial timing requires the unmodified length panel")
    if four:
        if not quality or cap or peers or (dispatch and (first_token or isolated)):
            raise ValueError("four-way replay needs default quality mode")
        if validation or holdout:
            raise ValueError("four-way replay uses a seed only")
        panel = four_panel(model, quality_seed)
        if first_token or isolated:
            panel = [[(ids, 1 if first_token else count)] for group in panel for ids, count in group]
            serial = True
    elif extended and not peers:
        panel = extended_panel(model)
    elif peers:
        if serial or cap or quality or holdout or dispatch:
            raise ValueError("paired lengths require the default scheduler and fixed generation lengths")
        panel = paired_lengths(result["files"]["tokenizer.json"])
    else:
        panel = serial_panel(result["files"]["tokenizer.json"]) if serial else schedule(model, quality, holdout=holdout, validation=validation, quality_seed=quality_seed)
    result["schedule"] = schedule_digest(panel)
    options = engine_options(16, "full" if full else "observe")
    if cache_dump:
        if not (scores and full):
            raise ValueError("cache dump requires full reductions and scores")
        options["worker_cls"] = "reduction_worker."+cache_dump
    if dispatch:
        options["worker_cls"] = "reduction_worker.Dispatch"
        result.update(steps=[], solo=[])
    if cap:
        options.update(max_num_batched_tokens=cap, enable_chunked_prefill=True)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=str(model), dtype="bfloat16", max_model_len=context, max_num_seqs=sequences,
        kv_cache_memory_bytes=kv_bytes, enable_prefix_caching=False,
        skip_tokenizer_init=True, **options))

    def params(n):
        return vllm.SamplingParams(temperature=0, max_tokens=n, ignore_eos=True,
                                   logprobs=5 if scores else None,
                                   detokenize=False, output_kind=RequestOutputKind.DELTA)

    async def generate(key, ids, length, origin):
        sampling = params(length)
        tokens, times = [], []
        margins = []
        accepted = (perf_counter_ns()-origin)//1000
        async for packet in engine.generate({"prompt_token_ids": ids}, sampling, str(key)):
            now = (perf_counter_ns()-origin)//1000
            delta = packet.outputs[0].token_ids
            if delta:
                token, = delta
                times.append(now)
                tokens.append(token)
                if scores:
                    distribution, = packet.outputs[0].logprobs
                    margins.append([[i, v.logprob] for i, v in distribution.items()])
        if len(tokens) != length:
            raise ValueError("incomplete token stream")
        if scores:
            return dict(id=key, tokens=tokens, margins=margins)
        return dict(id=key, accepted=accepted, tokens=tokens, times=times)

    try:
        cfg = engine.vllm_config.scheduler_config
        settings = runtime_settings(SimpleNamespace(llm_engine=engine), params(panel[0][0][1]))
        settings["reduction"], = await engine.collective_rpc("reduction_profile")
        result.update(version=vllm.__version__, runtime=settings, cap=cfg.max_num_batched_tokens,
                      chunked=cfg.enable_chunked_prefill, trials=[])
        if cache_dump:
            await engine.collective_rpc("start_capture")
        if serial:
            for i, (case,) in enumerate([panel[0]]+panel, -1):
                origin = perf_counter_ns()
                row = await generate(i+1, *case, origin)
                if not scores:
                    row["wall_us"] = (perf_counter_ns()-origin)//1000
                if i >= 0:
                    result["trials"].append([row])
            return result
        if four:
            for i, case in enumerate([panel[0]]+panel, -1):
                origin = perf_counter_ns()
                group = await asyncio.gather(*(generate(4*i+j+1, *item, origin)
                                               for j, item in enumerate(case)))
                if dispatch:
                    steps, = await engine.collective_rpc("take_dispatches")
                    if i >= 0:
                        result["steps"].append(steps)
                if i >= 0:
                    result["trials"].append(dict(wall_us=(perf_counter_ns()-origin)//1000, rows=group))
            return result
        for i, (a,b) in enumerate([panel[0]]+panel, -1):
            origin = perf_counter_ns()
            first = asyncio.create_task(generate(2*i+1, *a, origin))
            await asyncio.sleep(0.250 if peers else 0.110)
            second = generate(2*i+2, *b, origin)
            pair = await asyncio.gather(first, second)
            if dispatch:
                steps, = await engine.collective_rpc("take_dispatches")
                if i >= 0:
                    result["steps"].append(steps)
            if i >= 0:
                result["trials"].append(pair)
        if dispatch:
            for i, (_, (ids, _)) in enumerate(panel):
                row = await generate(1000+i, ids, 1, perf_counter_ns())
                steps, = await engine.collective_rpc("take_dispatches")
                result["solo"].append(dict(token=row["tokens"][0], steps=steps))
        return result
    finally:
        engine.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cap", type=int, default=0)
    parser.add_argument("--quality", action="store_true")
    probes = parser.add_mutually_exclusive_group()
    probes.add_argument("--products", dest="cache_dump", action="store_const", const="Products",
                        help="write short BF16 projections to MUXRT_PRODUCT_DIR")
    probes.add_argument("--cache-dump", action="store_const", const="Cache", help="append KV to MUXRT_CACHE_FILE")
    probes.add_argument("--attention-dump", dest="cache_dump", action="store_const", const="Attention",
                        help="append attention inputs and outputs to MUXRT_CACHE_FILE")
    parser.add_argument("--scores", action="store_true", help="record top five log probabilities without timing")
    parser.add_argument("--peers", action="store_true", help="paired length panel with 250 ms arrivals")
    parser.add_argument("--serial", action="store_true", help="one request at a time, forward and reverse")
    parser.add_argument("--holdout", action="store_true", help="run the independent quality panel")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--full-reduction", action="store_true", help="disable reduced BF16 matmul reductions")
    group.add_argument("--dispatch", action="store_true", help="audit token assignments and solo first tokens")
    parser.add_argument("--validation", action="store_true", help="run the fixed 20261216 quality panel")
    parser.add_argument("--quality-seed", type=int, help="seed for short tasks, seed+1 for long tasks")
    parser.add_argument("--extended", action="store_true", help="4096-token serial lookup panel")
    parser.add_argument("--four", action="store_true", help="simultaneous groups of four")
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--isolated", action="store_true", help="run each burst request separately")
    controls.add_argument("--first-token", action="store_true", help="replay four-way inputs one at a time")
    args = parser.parse_args()
    if args.holdout or args.validation or args.quality_seed is not None:
        args.quality = True
    result = asyncio.run(run(args.model, args.cap, args.quality, holdout=args.holdout, validation=args.validation, quality_seed=args.quality_seed,
                             dispatch=args.dispatch, full=args.full_reduction, serial=args.serial, extended=args.extended, four=args.four,
                             first_token=args.first_token, isolated=args.isolated, scores=args.scores,
                             peers=args.peers, cache_dump=args.cache_dump))
    args.output.write_text(json.dumps(result)+"\n")
