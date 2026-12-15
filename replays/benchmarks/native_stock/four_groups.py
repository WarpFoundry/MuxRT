"""Isolate prompt grouping effects on first tokens with recorded vLLM dispatches."""
from argparse import ArgumentParser
import shutil
import subprocess
import sys
import json
import os
from pathlib import Path

from staggered_panel import four_panel, identity, schedule_digest
from vllm_runtime import runtime_settings


def boundaries():
    for index in (25, 29, 15, 31):
        n = 607 if index in (25, 29) else 895
        for total in (n+1, n+2, n+16, n+32, n+33, n+34, n+52, n+64, n+65,
                      n+96, n+128, n+129, n+130, 1024, 1025, 1152):
            if total <= n or (n == 895 and total in (1024, 1025)):
                continue
            yield index, total


def run(model, disable):
    import vllm
    panel = four_panel(model, 408024)
    result = dict(identity(model), schedule=schedule_digest(panel), version=vllm.__version__, trials=[])
    options = {"enable_flashinfer_autotune": False} if disable else {}
    llm = vllm.LLM(**options, model=str(model), dtype="bfloat16", max_model_len=1024, max_num_seqs=4,
                   max_num_batched_tokens=2048, enable_chunked_prefill=True,
                   block_size=16, kv_cache_memory_bytes=603979776, enable_prefix_caching=False,
                   skip_tokenizer_init=True, worker_cls="reduction_worker.Dispatch")
    params = vllm.SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, detokenize=False)
    result.update(disable_stream_k=os.environ.get("FLASHINFER_FP4_GEMM_DISABLE_STREAM_K")=="1",
                  autotune=llm.llm_engine.vllm_config.kernel_config.enable_flashinfer_autotune,
                  runtime=runtime_settings(llm, params, "observe"),
                  cap=llm.llm_engine.vllm_config.scheduler_config.max_num_batched_tokens)
    llm.collective_rpc("take_dispatches")
    for index, total in boundaries():
        ids = panel[index//2][3][0]
        for filler in (16, 9707):
            prompts = [dict(prompt_token_ids=x) for x in (ids, [filler]*(total-len(ids)))]
            replies = llm.generate(prompts, params, use_tqdm=False)
            steps, = llm.collective_rpc("take_dispatches")
            if steps != [[len(ids), total-len(ids)]]:
                raise ValueError("prompts were not scheduled in a single step")
            result["trials"].append(dict(index=index, total=total, filler=filler,
                                         steps=steps, token=replies[0].outputs[0].token_ids[0]))
    return result


def replay(model, output):
    # FlashInfer can replace invalidated tactics on disk. Never let a
    # diagnostic write to a user's normal inference cache.
    output.mkdir(parents=True)
    for mode in ("control", "restricted", "repeat", "untuned"):
        cache = output/("cache-"+mode)
        if mode != "control":
            shutil.copytree(output/"cache-control", cache)
        subprocess.run([sys.executable, __file__, model, output, "--arm", mode],
                       env=dict(os.environ, FLASHINFER_AUTOTUNE_CACHE_DIR=str(cache)), check=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=("control", "restricted", "repeat", "untuned"))
    args = parser.parse_args()
    if args.arm:
        cache = args.output/("cache-"+args.arm)
        if os.getenv("FLASHINFER_AUTOTUNE_CACHE_DIR") != str(cache):
            parser.error("run the full comparison in a fresh directory")
        os.environ["FLASHINFER_FP4_GEMM_DISABLE_STREAM_K"] = "1" if args.arm == "restricted" else "0"
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        result = run(args.model, args.arm == "untuned")
        (args.output/(args.arm+".json")).write_text(json.dumps(result)+"\n")
    else:
        replay(args.model, args.output.resolve())
