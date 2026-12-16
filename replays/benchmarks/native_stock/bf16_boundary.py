"""Untimed, single-request probe of the compiled BF16 reference."""
from argparse import ArgumentParser
import asyncio
import json
import os
from pathlib import Path

from staggered_panel import quality_rows, schedule_digest


async def capture(model, folder, seed=408024, lookup=7, asynchronous=False):
    import vllm
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm_runtime import bf16_kv_bytes
    ids = quality_rows(model, quality_seed=seed)[1][lookup]["tokens"]
    config = json.loads((model/"config.json").read_text())
    os.environ["MUXRT_CACHE_FILE"] = str(folder/"attention")
    os.environ["MUXRT_PRODUCT_DIR"] = str(folder)
    if (folder/"attention").exists():
        raise ValueError("use an empty directory")
    options = dict(model=str(model), dtype="bfloat16", max_model_len=1024, max_num_seqs=4,
                   kv_cache_memory_bytes=bf16_kv_bytes(config, 4), block_size=16, enable_prefix_caching=False,
                   skip_tokenizer_init=True, worker_cls="reduction_worker.Boundaries")
    sample = vllm.SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, detokenize=False)
    prompt = {"prompt_token_ids": ids}
    if asynchronous:
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**options))

        async def issue(key):
            async for packet in engine.generate(prompt, sample, key):
                if packet.finished:
                    return list(packet.outputs[0].token_ids)
            raise ValueError("missing output")

        try:
            before = await issue("before")
            await engine.collective_rpc("start_capture")
            after = await issue("after")
            policy, = await engine.collective_rpc("reduction_profile")
        finally:
            engine.shutdown()
    else:
        engine = vllm.LLM(**options)

        def generate():
            reply, = engine.generate([prompt], sample, use_tqdm=False)
            return list(reply.outputs[0].token_ids)

        before = generate()
        engine.collective_rpc("start_capture")
        after = generate()
        policy, = engine.collective_rpc("reduction_profile")
    if before != after or policy["bf16_reduced"] or not (folder/"11-y").exists():
        raise ValueError("invalid or incomplete trace")
    receipt = dict(version=vllm.__version__, seed=seed, lookup=lookup, asynchronous=asynchronous,
                   ids=schedule_digest(ids), before=before, after=after, policy=policy)
    (folder/"receipt.json").write_text(json.dumps(receipt)+"\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, default=408024)
    parser.add_argument("--lookup", type=int, default=7)
    parser.add_argument("--asynchronous", action="store_true")
    asyncio.run(capture(**vars(parser.parse_args())))
