"""External SGLang 1.0.0 token-ID comparison worker, outside MuxRT."""
import asyncio
import json
import os
from pathlib import Path
import sys


SAMPLING = dict(temperature=0, ignore_eos=True)


def scheduler(*args, **kwargs):
    import torch
    from sglang.srt.managers import scheduler as module

    # Match the vLLM full-reduction replay. Extend only the startup
    # receipt, leaving request scheduling and model execution untouched.
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    original = module.Scheduler.get_init_info

    def receipt(self):
        runner = self.tp_worker.model_runner
        audit = dict(eager=not runner.decode_cuda_graph_captured)
        if getattr(runner.model.config, "tie_word_embeddings", False):
            embed, head = runner.model.get_embed_and_head()
            audit["tied_head_equal"] = torch.equal(embed, head)
        return dict(original(self), comparison=dict(**audit,
            torch=str(torch.__version__), dtype=str(runner.dtype),
            head_dtype=str(runner.model.lm_head.weight.dtype),
            kv_dtype=str(runner.kv_cache_dtype), block_size=self.page_size,
            attention=type(runner.attn_backend).__name__,
            bf16_reduced=bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)))

    module.Scheduler.get_init_info = receipt
    module.run_scheduler_process(*args, **kwargs)


def serve(model, out, fixed_tokens=None, single_capacity=None):
    from sglang.srt.entrypoints.engine import Engine

    class ExternalEngine(Engine):
        run_scheduler_process_func = staticmethod(scheduler)

    slots = 1 if single_capacity else 4
    # SGLang reserves a whole page plus one token after rounding the prompt up.
    pool = ((single_capacity+15)//16+2)*16 if single_capacity else 4096
    engine = ExternalEngine(
        model_path=str(model), dtype="bfloat16", kv_cache_dtype="bf16",
        context_length=single_capacity or 1024, max_running_requests=slots, max_total_tokens=pool,
        page_size=16, disable_radix_cache=True, skip_tokenizer_init=True,
        stream_interval=1, incremental_streaming_output=True, log_level="error",
        cuda_graph_max_bs_decode=slots)
    try:
        info = engine.get_server_info()
        state, = info["internal_states"]
        cfg = dict(info["comparison"], **SAMPLING, capacity=info["max_total_num_tokens"],
                   sequences=state["effective_max_running_requests_per_dp"],
                   max_len=state["context_length"], world_size=state["world_size"],
                   prefix=not state["disable_radix_cache"], quantization=state["quantization"],
                   speculative=bool(state["speculative_algorithm"]),
                   skip_tokenizer=state["skip_tokenizer_init"],
                   stream_interval=state["stream_interval"])
        if single_capacity:
            cfg.update(max_tokens=fixed_tokens)
        print(json.dumps(dict(version=info["version"], runtime=cfg)), file=out, flush=True)
        for line in sys.stdin:
            jobs = json.loads(line)
            engine.loop.run_until_complete(batch(engine, out, jobs, fixed_tokens))
    finally:
        engine.shutdown()


async def batch(engine, out, jobs, fixed_tokens=None):
    if fixed_tokens is not None and (len(jobs) != 1 or jobs[0]["input"]["max_new_tokens"] != fixed_tokens):
        raise ValueError("unexpected single-stream budget")

    async def generate(job):
        request = job["input"]
        n = request["max_new_tokens"]
        params = dict(SAMPLING, max_new_tokens=n)
        if fixed_tokens == 1:
            packet = await engine.async_generate(input_ids=request["input_ids"], sampling_params=params, stream=False)
            ids = packet["output_ids"]
            if len(ids) != 1:
                reason = packet.get("meta_info", {}).get("finish_reason")
                raise ValueError(f"expected one SGLang answer for {job['id']}, got {len(ids)} ({reason})")
            print(json.dumps(dict(id=job["id"], ok=dict(token_ids=ids))), file=out, flush=True)
            return
        packets = await engine.async_generate(input_ids=request["input_ids"],
                                              sampling_params=params, stream=True)
        tokens = []
        async for packet in packets:
            ids = packet["output_ids"]
            if len(ids) != 1 or len(tokens) >= n:
                raise ValueError("expected exactly one SGLang token per update")
            tokens.extend(ids)
            if fixed_tokens is not None and 1 < len(tokens) < n:
                continue
            if len(tokens) < n:
                reply = dict(id=job["id"], delta=dict(index=len(tokens)-1, token_id=ids[0]))
            else:
                reply = dict(id=job["id"], ok=dict(token_ids=tokens))
            print(json.dumps(reply, separators=(",", ":")), file=out, flush=True)
        if len(tokens) != n:
            raise ValueError("truncated SGLang response")

    await asyncio.gather(*(generate(job) for job in jobs))


if __name__ == "__main__":
    with os.fdopen(os.dup(1), "w") as output:
        os.dup2(2, 1)
        if len(sys.argv) not in (2, 4):
            raise ValueError("expected MODEL [TOKENS CAPACITY]")
        serve(Path(sys.argv[1]), output, *map(int, sys.argv[2:]))
