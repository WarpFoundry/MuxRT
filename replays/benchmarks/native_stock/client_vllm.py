"""Token and final-only vLLM adapter for the shared client, outside the product."""
import asyncio
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


async def serve(model, out, fixed_tokens=None):
    import vllm
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm_runtime import bf16_kv_bytes, engine_options, runtime_settings

    config = json.loads((model / "config.json").read_text())
    kv = bf16_kv_bytes(config, 4)
    policy = "observe" if config.get("quantization_config") else "full"
    extra = {}
    backend = os.environ.get("MUXRT_BENCH_VLLM_MOE_BACKEND")
    if backend:
        if not (config.get("num_experts") or config.get("num_local_experts")):
            raise ValueError("MoE backend requested for a dense checkpoint")
        extra["moe_backend"] = backend
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=str(model), dtype="bfloat16", max_model_len=1024, max_num_seqs=4,
        kv_cache_memory_bytes=kv, enable_prefix_caching=False, skip_tokenizer_init=True,
        **engine_options(16, policy), **extra))

    def params(n, stream=False):
        return vllm.SamplingParams(temperature=0, max_tokens=n, ignore_eos=True,
                                   detokenize=False, output_kind=RequestOutputKind.DELTA if stream else RequestOutputKind.FINAL_ONLY)

    async def generate(job):
        request = job["input"]
        prompt = {"prompt_token_ids": request["input_ids"]}
        stream = request.get("stream", False)
        tokens = []
        if fixed_tokens is not None and request["max_new_tokens"] != fixed_tokens:
            raise ValueError("unexpected generation budget")
        sampling = params(request["max_new_tokens"], stream)
        async for packet in engine.generate(prompt, sampling, job["id"]):
            chunk = packet.outputs[0].token_ids
            if stream and len(chunk) != 1:
                raise ValueError(f"expected one token per vLLM update, got {len(chunk)} "
                                 f"after {len(tokens)} of {request['max_new_tokens']} tokens")
            tokens.extend(chunk)
            if packet.finished:
                reply = dict(id=job["id"], ok=dict(token_ids=tokens))
            else:
                reply = dict(id=job["id"], delta=dict(index=len(tokens)-1, token_id=tokens[-1]))
            print(json.dumps(reply, separators=(",", ":")), file=out, flush=True)
    try:
        settings = runtime_settings(SimpleNamespace(llm_engine=engine), params(64 if fixed_tokens is None else fixed_tokens))
        if backend:
            settings["moe_backend"] = engine.vllm_config.kernel_config.moe_backend
            if settings["moe_backend"] != backend:
                raise ValueError("vLLM resolved a different MoE backend")
        settings["reduction"], = await engine.collective_rpc("reduction_profile")
        print(json.dumps(dict(version=vllm.__version__, runtime=settings)), file=out, flush=True)
        for line in sys.stdin:
            await asyncio.gather(*(generate(job) for job in json.loads(line)))
    finally:
        engine.shutdown()


if __name__ == "__main__":
    # Keep worker logs off the client's protocol pipe, including native writes.
    with os.fdopen(os.dup(1), "w") as output:
        os.dup2(2, 1)
        asyncio.run(serve(Path(sys.argv[1]), output, int(sys.argv[2]) if len(sys.argv) > 2 else None))
